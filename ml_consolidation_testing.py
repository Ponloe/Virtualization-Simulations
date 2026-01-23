"""
ML-Enhanced VM Consolidation - Complete Testing Framework
Author: Soponloe Sovann, Sophana Phat, Vanhong Luy
Course: CS493 Virtualization
Date: January 2026

This module provides the complete simulation with FFD baseline and ML-enhanced approach
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from collections import deque
from datetime import datetime
import os


# ============================================================================
# WORKLOAD PREDICTOR (ML Component)
# ============================================================================

class WorkloadPredictor:
    """
    Predicts future VM workload using moving average.
    Can be extended with LSTM later.
    """
    
    def __init__(self, history_window=5, prediction_horizon=5):
        """
        Args:
            history_window: How many past steps to consider (k)
            prediction_horizon: How far ahead to predict (Δt)
        """
        self.history_window = history_window
        self.prediction_horizon = prediction_horizon
        self.vm_history = {}  # Track each VM's workload history
    
    def record_workload(self, vm_id, workload):
        """Record actual workload for a VM"""
        if vm_id not in self.vm_history:
            self.vm_history[vm_id] = deque(maxlen=self.history_window)
        self.vm_history[vm_id].append(workload)
    
    def predict_vm_workload(self, vm_id):
        """
        Predict future workload using Exponential Weighted Moving Average (EWMA).
        Formula: ŵᵥ[t] = α·wᵥ[t-1] + (1-α)·ŵᵥ[t-1]
        """
        if vm_id not in self.vm_history or len(self.vm_history[vm_id]) < 2:
            return None
        
        history = list(self.vm_history[vm_id])
        alpha = 0.3  # Weight for recent observations
        
        # EWMA calculation
        predicted = history[0]
        for value in history[1:]:
            predicted = alpha * value + (1 - alpha) * predicted
        
        # Add trend component
        if len(history) >= 3:
            recent_trend = (history[-1] - history[-3]) / 2
            predicted += recent_trend * 0.5  # Adjust for trend later on 
        
        return predicted
        
    def predict_host_utilization(self, host, datacenter):
        """
        Predict future utilization of a host.
        Formula: ŵₕ[t] = Σᵥ ŵᵥ[t]
        """
        total_predicted = 0
        for vm in host.vms:
            predicted = self.predict_vm_workload(vm.id)
            if predicted is not None:
                total_predicted += predicted
            else:
                # Fallback: use current if no history
                total_predicted += vm.usage_history[-1] if vm.usage_history else 0
        
        predicted_util = total_predicted / host.cpu_capacity if host.cpu_capacity > 0 else 0
        return min(predicted_util, 1.5)  # Cap at 150% for overcommit scenarios


# ============================================================================
# ML CONSOLIDATION AGENT (Decision-Making Component)
# ============================================================================

class MLConsolidationAgent:
    """
    Decision-making agent using decision rules with prediction.
    """
    
    def __init__(self, predictor, threshold_low=0.2, threshold_high=0.8):
        """
        Args:
            predictor: WorkloadPredictor instance
            threshold_low: Underload threshold (20%)
            threshold_high: Overload threshold (80%)
        """
        self.predictor = predictor
        self.threshold_low = threshold_low
        self.threshold_high = threshold_high
    
    def decide_migrations(self, datacenter):
        """
        Main decision-making function.
        
        Returns:
            List of (VM, target_host) tuples representing migration actions
        """
        migrations = []
        
        # Classify hosts as underloaded or overloaded
        underloaded_hosts = []
        overloaded_hosts = []
        
        for host in datacenter.hosts:
            current_util = host.get_current_utilization(0)  # Get last utilization
            predicted_util = self.predictor.predict_host_utilization(host, datacenter)
            
            # Decision logic based on BOTH current AND predicted state
            if current_util < self.threshold_low and predicted_util < self.threshold_low:
                underloaded_hosts.append(host)
            elif current_util > self.threshold_high or predicted_util > self.threshold_high:
                overloaded_hosts.append(host)
        
        # Step 1: Migrate from overloaded hosts first
        for host in overloaded_hosts:
            migrations.extend(self._select_vms_for_migration(host, datacenter))
        
        # Step 2: Migrate from underloaded hosts
        for host in underloaded_hosts:
            migrations.extend(self._select_vms_for_migration(host, datacenter))
        
        return migrations
    
    def _select_vms_for_migration(self, source_host, datacenter):
        """
        Select which VMs to migrate from a host.
        Uses FFD strategy: largest VMs first.
        
        Returns:
            List of (VM, target_host) tuples
        """
        migrations = []
        
        # Sort VMs by resource requirement (largest first) - FFD strategy
        vms_sorted = sorted(source_host.vms, key=lambda v: v.max_cpu, reverse=True)
        
        for vm in vms_sorted:
            # Find best-fit target host
            target = self._find_best_fit_host(vm, source_host, datacenter)
            
            if target is not None:
                migrations.append((vm, target))
        
        return migrations
    
    def _find_best_fit_host(self, vm, source_host, datacenter):
        """
        Find best-fit host for VM using Best-Fit Decreasing strategy.
        Best-Fit: Choose host with smallest remaining capacity that fits VM.
        """
        candidates = []
        
        for host in datacenter.hosts:
            if host == source_host:
                continue  # Can't migrate to same host
            
            available_capacity = (host.cpu_capacity * 1.2) - host.get_allocated_cpu()
            
            if available_capacity >= vm.max_cpu:
                # This host can fit the VM
                # Metric: how much free space left after placing VM
                fragmentation = available_capacity - vm.max_cpu
                candidates.append((fragmentation, host))
        
        if not candidates:
            return None  # No suitable host
        
        # Choose host with SMALLEST fragmentation (best fit)
        best_fit_host = min(candidates, key=lambda x: x[0])[1]
        return best_fit_host
    
    def execute_migrations(self, migrations, datacenter):
        """
        Execute a list of migration decisions.
        
        Args:
            migrations: List of (VM, target_host) tuples
            datacenter: Datacenter instance
        
        Returns:
            Number of successful migrations
        """
        successful_migrations = 0
        
        for vm, target_host in migrations:
            # Find source host
            source_host = next((h for h in datacenter.hosts if vm in h.vms), None)
            
            if source_host is None:
                continue  # VM not found
            
            # Try to execute migration
            if target_host.add_vm(vm):
                source_host.remove_vm(vm)
                successful_migrations += 1
        
        return successful_migrations


# ============================================================================
# VM CLASS (DATA PLANE)
# ============================================================================

class VM:
    def __init__(self, id, max_cpu):
        self.id = id
        self.max_cpu = max_cpu
        self.usage_history = []
    
    def get_current_usage(self, step, scenario='steady'):
        """
        Simulate dynamic workload based on scenario with more realistic patterns.
        """
        
        if scenario == 'steady':
            # Add daily pattern (24-hour cycle approximated)
            daily_pattern = 0.3 * np.sin(step / 20)  # Slower oscillation
            base = self.max_cpu * (0.4 + daily_pattern + 0.2 * np.sin(step / 5))
        
        elif scenario == 'peak':
            # Multiple peak periods during the day
            if 30 <= step <= 60 or 100 <= step <= 130:  # Two peak periods
                base = self.max_cpu * (0.8 + 0.15 * np.sin(step / 8))
            elif 70 <= step <= 90:  # Valley period
                base = self.max_cpu * (0.3 + 0.1 * np.sin(step / 8))
            else:
                base = self.max_cpu * (0.5 + 0.2 * np.sin(step / 8))
        
        elif scenario == 'variable':
            # Flash crowds and sustained loads
            peak1 = 0.4 * np.exp(-((step - 30) ** 2) / 50)  # Sharp peak
            peak2 = 0.3 * np.exp(-((step - 80) ** 2) / 100)  # Gradual peak
            sustained = 0.2 if 100 <= step <= 150 else 0
            base = self.max_cpu * (0.4 + 0.2 * np.sin(step / 10) + peak1 + peak2 + sustained)
        
        else:
            base = self.max_cpu * (0.5 + 0.3 * np.sin(step / 10))
        
        # Add bursty noise (not uniform)
        if np.random.random() < 0.1:  # 10% chance of spike
            noise = np.random.uniform(0.1 * self.max_cpu, 0.3 * self.max_cpu)
        else:
            noise = np.random.uniform(-0.05 * self.max_cpu, 0.05 * self.max_cpu)
        
        usage = max(0, min(self.max_cpu, base + noise))
        self.usage_history.append(usage)
        return usage


# ============================================================================
# HOST CLASS (DATA PLANE)
# ============================================================================

class Host:
    def __init__(self, id, cpu_capacity):
        self.id = id
        self.cpu_capacity = cpu_capacity
        self.vms = []
        self.utilization_history = []
        self.is_powered_on = True
    
    
    def get_current_utilization(self, step):
        total_usage = sum(vm.get_current_usage(step) for vm in self.vms)
        util = total_usage / self.cpu_capacity if self.cpu_capacity > 0 else 0
        self.utilization_history.append(util)
        return util
    
    def add_vm(self, vm):
        if self.get_allocated_cpu() + vm.max_cpu <= self.cpu_capacity * 1.2:
            self.vms.append(vm)
            return True
        return False
    
    def remove_vm(self, vm):
        if vm in self.vms:
            self.vms.remove(vm)
            return True
        return False
    
    def get_allocated_cpu(self):
        return sum(vm.max_cpu for vm in self.vms)
    
    def get_power_consumption(self, util):
        """Power model with power states"""
        if not self.is_powered_on or len(self.vms) == 0:
            return 0  # Powered off
        elif util < 0.01:
            return 50  # Idle power (not zero)
        else:
            return 100 + 200 * (util ** 2)  # Active power


# ============================================================================
# DATACENTER CLASS (CONTROL PLANE)
# ============================================================================

class Datacenter:
    def __init__(self, num_hosts=5, host_cpu=100, num_vms=10, 
                vm_cpus=[20, 30, 25, 15]*3, use_ml=False, 
                consolidation_interval=10, migration_energy_cost=50):
        self.num_hosts = num_hosts
        self.host_cpu = host_cpu
        self.hosts = [Host(i, host_cpu) for i in range(num_hosts)]
        self.vms = [VM(i, vm_cpus[i % len(vm_cpus)]) for i in range(num_vms)]
        self._initial_placement()
        
        self.energy_history = []
        self.migration_count = 0
        self.overload_events = 0
        self.migration_history = []  # Track when migrations occur
        self.migration_energy_cost = migration_energy_cost 
        
        # ML Components
        self.use_ml = use_ml
        self.consolidation_interval = consolidation_interval
        
        if use_ml:
            self.predictor = WorkloadPredictor(history_window=5, prediction_horizon=5)
            self.ml_agent = MLConsolidationAgent(
                predictor=self.predictor,
                threshold_low=0.2,
                threshold_high=0.8
            )
        
        self.consolidation_method = "ML" if use_ml else "FFD"
    
    def _initial_placement(self):
        """Randomly assign VMs to hosts"""
        np.random.shuffle(self.vms)
        for vm in self.vms:
            for host in self.hosts:
                if host.add_vm(vm):
                    break
    
    def run_step(self, step, scenario='steady'):
        """Run one simulation step"""
        
        # Record workloads for ML predictor
        if self.use_ml:
            for vm in self.vms:
                current_usage = vm.get_current_usage(step, scenario)
                self.predictor.record_workload(vm.id, current_usage)
        else:
            # Still need to get usage for baseline
            for vm in self.vms:
                vm.get_current_usage(step, scenario)
        
        # Calculate energy consumption BEFORE power management
        total_energy = 0
        for host in self.hosts:
            util = host.get_current_utilization(step)
            power = host.get_power_consumption(util)
            total_energy += power
            
            # Track overload events (SLA violations)
            if util > 1.0:
                self.overload_events += 1
        
        # Power management: turn off empty hosts
        for host in self.hosts:
            if len(host.vms) == 0:
                host.is_powered_on = False
            elif len(host.vms) > 0 and not host.is_powered_on:
                # Add power-on energy cost
                total_energy += 200  # Boot energy cost
                host.is_powered_on = True
        
        # Store energy for this step
        self.energy_history.append(total_energy)
        
        # Consolidation decision
        if step % self.consolidation_interval == 0 and step > 0:
            if self.use_ml:
                self._consolidate_with_ml()
            else:
                self._consolidate_with_ffd()
    
    def _consolidate_with_ml(self):
        """ML-based consolidation"""
        migrations = self.ml_agent.decide_migrations(self)
        executed = self.ml_agent.execute_migrations(migrations, self)
        self.migration_count += executed
        self.migration_history.append(executed)
        
        # Migration energy cost
        migration_overhead = executed * self.migration_energy_cost
        if len(self.energy_history) > 0:
            self.energy_history[-1] += migration_overhead
    
    def _consolidate_with_ffd(self):
        """FFD-based consolidation (baseline)"""
        migrations_this_round = 0  # Track migrations in this consolidation round
        
        # Make thresholds more aggressive for FFD to trigger more often
        underloaded = [h for h in self.hosts 
                    if h.get_current_utilization(0) < 0.3 and len(h.vms) > 0]
        overloaded = [h for h in self.hosts 
                    if h.get_current_utilization(0) > 0.75]
        
        # FFD attempts to consolidate ALL VMs from underloaded hosts
        for host in underloaded:
            vms_to_migrate = list(host.vms)
            for vm in sorted(vms_to_migrate, key=lambda v: v.max_cpu, reverse=True):
                if self._migrate_vm(vm, host):
                    migrations_this_round += 1
        
        # For overloaded, migrate smallest VMs first
        for host in overloaded:
            vms_to_migrate = sorted(host.vms, key=lambda v: v.max_cpu)
            for vm in vms_to_migrate:
                if self._migrate_vm(vm, host):
                    migrations_this_round += 1
                    if host.get_current_utilization(0) < 0.8:
                        break
        
        # Update total migration count and add energy cost
        self.migration_count += migrations_this_round
        self.migration_history.append(migrations_this_round)
        
        # Add migration energy cost
        if migrations_this_round > 0 and len(self.energy_history) > 0:
            self.energy_history[-1] += migrations_this_round * self.migration_energy_cost

    def _migrate_vm(self, vm, source_host):
        """Migrate a single VM using First-Fit"""
        candidates = sorted([h for h in self.hosts if h != source_host], 
                           key=lambda h: h.get_allocated_cpu(), reverse=True)
        for target in candidates:
            if target.add_vm(vm):
                source_host.remove_vm(vm)
                return True
        return False
    
    def get_metrics(self):
        """Calculate all performance metrics"""
        total_energy = sum(self.energy_history)
        avg_power = total_energy / len(self.energy_history) if self.energy_history else 0
        sla_violation_rate = (self.overload_events / len(self.energy_history) * 100) if self.energy_history else 0
        
        return {
            'total_energy': total_energy,
            'avg_power': avg_power,
            'migrations': self.migration_count,
            'overload_events': self.overload_events,
            'sla_violation_rate': sla_violation_rate,
            'method': self.consolidation_method
        }


# ============================================================================
# EXPERIMENT RUNNER
# ============================================================================

class ExperimentRunner:
    """Runs comparison experiments between FFD and ML approaches"""
    
    def __init__(self, num_hosts=5, host_cpu=100, num_vms=10, 
                 vm_cpus=[20, 30, 25, 15]*3, num_steps=100, 
                 consolidation_interval=10):
        self.num_hosts = num_hosts
        self.host_cpu = host_cpu
        self.num_vms = num_vms
        self.vm_cpus = vm_cpus
        self.num_steps = num_steps
        self.consolidation_interval = consolidation_interval
        self.results = {}
    
    def run_scenario(self, scenario_name, scenario_type='steady'):
        """
        Run a complete scenario with both FFD and ML approaches
        
        Args:
            scenario_name: Name for results
            scenario_type: 'steady', 'peak', or 'variable'
        """
        print(f"\n{'='*70}")
        print(f"Running Scenario: {scenario_name} ({scenario_type})")
        print(f"{'='*70}")
        
        # Run FFD baseline
        print(f"\n[1/2] Running FFD baseline...")
        dc_ffd = Datacenter(
            num_hosts=self.num_hosts,
            host_cpu=self.host_cpu,
            num_vms=self.num_vms,
            vm_cpus=self.vm_cpus,
            use_ml=False,
            consolidation_interval=self.consolidation_interval
        )
        
        for step in range(self.num_steps):
            dc_ffd.run_step(step, scenario=scenario_type)
        
        ffd_metrics = dc_ffd.get_metrics()
        print(f"   Total Energy: {ffd_metrics['total_energy']:.2f} Wh")
        print(f"   SLA Violations: {ffd_metrics['overload_events']}")
        print(f"   Migrations: {ffd_metrics['migrations']}")
        
        # Run ML approach
        print(f"\n[2/2] Running ML-enhanced approach...")
        dc_ml = Datacenter(
            num_hosts=self.num_hosts,
            host_cpu=self.host_cpu,
            num_vms=self.num_vms,
            vm_cpus=self.vm_cpus,
            use_ml=True,
            consolidation_interval=self.consolidation_interval
        )
        
        for step in range(self.num_steps):
            dc_ml.run_step(step, scenario=scenario_type)
        
        ml_metrics = dc_ml.get_metrics()
        print(f"   Total Energy: {ml_metrics['total_energy']:.2f} Wh")
        print(f"   SLA Violations: {ml_metrics['overload_events']}")
        print(f"   Migrations: {ml_metrics['migrations']}")
        
        # Calculate improvements
        energy_savings = ((ffd_metrics['total_energy'] - ml_metrics['total_energy']) / 
                         ffd_metrics['total_energy'] * 100)
        sla_improvement = ((ffd_metrics['overload_events'] - ml_metrics['overload_events']) / 
                          max(ffd_metrics['overload_events'], 1) * 100)
        
        print(f"\n--- IMPROVEMENTS ---")
        print(f"Energy Savings: {energy_savings:.2f}%")
        print(f"SLA Improvement: {sla_improvement:.2f}%")
        
        # Store results
        self.results[scenario_name] = {
            'ffd': ffd_metrics,
            'ml': ml_metrics,
            'improvements': {
                'energy_savings': energy_savings,
                'sla_improvement': sla_improvement
            },
            'datacenters': {
                'ffd': dc_ffd,
                'ml': dc_ml
            }
        }
        
        return self.results[scenario_name]
    
    def run_all_scenarios(self):
        """Run all three scenarios"""
        scenarios = [
            ('Steady Load', 'steady'),
            ('Peak Load', 'peak'),
            ('Variable Load', 'variable')
        ]
        
        for scenario_name, scenario_type in scenarios:
            self.run_scenario(scenario_name, scenario_type)
        
        return self.results
    
    def generate_report(self):
        """Generate a text report of all results"""
        report = "="*80 + "\n"
        report += "VM CONSOLIDATION EXPERIMENT REPORT\n"
        report += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        report += "="*80 + "\n\n"
        
        report += f"Configuration:\n"
        report += f"  Hosts: {self.num_hosts}\n"
        report += f"  VMs: {self.num_vms}\n"
        report += f"  Steps: {self.num_steps}\n"
        report += f"  Consolidation Interval: {self.consolidation_interval}\n\n"
        
        report += "SCENARIO RESULTS:\n"
        report += "="*80 + "\n"
        
        all_energy_savings = []
        all_sla_improvements = []
        
        for scenario_name, results in self.results.items():
            report += f"\n{scenario_name}:\n"
            report += "-" * 80 + "\n"
            
            ffd = results['ffd']
            ml = results['ml']
            imp = results['improvements']
            
            report += f"  FFD Baseline:\n"
            report += f"    Total Energy: {ffd['total_energy']:.2f} Wh\n"
            report += f"    Avg Power: {ffd['avg_power']:.2f} W\n"
            report += f"    SLA Violations: {ffd['overload_events']}\n"
            report += f"    SLA Violation Rate: {ffd['sla_violation_rate']:.2f}%\n"
            report += f"    Migrations: {ffd['migrations']}\n\n"
            
            report += f"  ML-Enhanced:\n"
            report += f"    Total Energy: {ml['total_energy']:.2f} Wh\n"
            report += f"    Avg Power: {ml['avg_power']:.2f} W\n"
            report += f"    SLA Violations: {ml['overload_events']}\n"
            report += f"    SLA Violation Rate: {ml['sla_violation_rate']:.2f}%\n"
            report += f"    Migrations: {ml['migrations']}\n\n"
            
            report += f"  Improvements:\n"
            report += f"    Energy Savings: {imp['energy_savings']:.2f}%\n"
            report += f"    SLA Improvement: {imp['sla_improvement']:.2f}%\n"
            
            all_energy_savings.append(imp['energy_savings'])
            all_sla_improvements.append(imp['sla_improvement'])
        
        # Summary statistics
        report += "\n" + "="*80 + "\n"
        report += "SUMMARY STATISTICS:\n"
        report += "="*80 + "\n"
        report += f"Average Energy Savings: {np.mean(all_energy_savings):.2f}%\n"
        report += f"Average SLA Improvement: {np.mean(all_sla_improvements):.2f}%\n"
        report += f"Combined Average: {(np.mean(all_energy_savings) + np.mean(all_sla_improvements))/2:.2f}%\n"
        
        return report
    
    def save_results(self, output_dir='./results'):
        """Save all results to JSON and text files"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save JSON results
        json_results = {}
        for scenario, results in self.results.items():
            json_results[scenario] = {
                'ffd': results['ffd'],
                'ml': results['ml'],
                'improvements': results['improvements']
            }
        
        with open(f'{output_dir}/results.json', 'w') as f:
            json.dump(json_results, f, indent=2)
        
        # Save text report
        report = self.generate_report()
        with open(f'{output_dir}/report.txt', 'w') as f:
            f.write(report)
        
        print(f"\n✓ Results saved to {output_dir}/")
        
        return output_dir
    
    def plot_results(self, output_dir='./results'):
        """Generate comparison plots"""
        os.makedirs(output_dir, exist_ok=True)
        
        scenarios = list(self.results.keys())
        
        # Extract metrics
        ffd_energy = [self.results[s]['ffd']['total_energy'] for s in scenarios]
        ml_energy = [self.results[s]['ml']['total_energy'] for s in scenarios]
        ffd_violations = [self.results[s]['ffd']['overload_events'] for s in scenarios]
        ml_violations = [self.results[s]['ml']['overload_events'] for s in scenarios]
        
        # Create comparison plots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Energy Comparison
        x = np.arange(len(scenarios))
        width = 0.35
        axes[0, 0].bar(x - width/2, ffd_energy, width, label='FFD', alpha=0.8)
        axes[0, 0].bar(x + width/2, ml_energy, width, label='ML', alpha=0.8)
        axes[0, 0].set_ylabel('Total Energy (Wh)')
        axes[0, 0].set_title('Total Energy Consumption Comparison')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(scenarios)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # Plot 2: SLA Violations Comparison
        axes[0, 1].bar(x - width/2, ffd_violations, width, label='FFD', alpha=0.8)
        axes[0, 1].bar(x + width/2, ml_violations, width, label='ML', alpha=0.8)
        axes[0, 1].set_ylabel('Number of Violations')
        axes[0, 1].set_title('SLA Violations Comparison')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(scenarios)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Plot 3: Energy Savings Percentage
        energy_savings = [
            (self.results[s]['improvements']['energy_savings']) for s in scenarios
        ]
        axes[1, 0].bar(scenarios, energy_savings, alpha=0.8, color='green')
        axes[1, 0].set_ylabel('Energy Savings (%)')
        axes[1, 0].set_title('ML Energy Savings vs FFD')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        axes[1, 0].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        
        # Plot 4: SLA Improvement Percentage
        sla_improvement = [
            (self.results[s]['improvements']['sla_improvement']) for s in scenarios
        ]
        axes[1, 1].bar(scenarios, sla_improvement, alpha=0.8, color='orange')
        axes[1, 1].set_ylabel('SLA Improvement (%)')
        axes[1, 1].set_title('ML SLA Improvement vs FFD')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        axes[1, 1].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/comparison.png', dpi=300, bbox_inches='tight')
        print(f"✓ Comparison plot saved to {output_dir}/comparison.png")
        plt.close()
        
        # Plot energy time series for each scenario
        for scenario_name, results in self.results.items():
            dc_ffd = results['datacenters']['ffd']
            dc_ml = results['datacenters']['ml']
            
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(dc_ffd.energy_history, label='FFD', linewidth=2, alpha=0.7)
            ax.plot(dc_ml.energy_history, label='ML', linewidth=2, alpha=0.7)
            ax.fill_between(range(len(dc_ffd.energy_history)), 
                           dc_ffd.energy_history, 
                           dc_ml.energy_history, 
                           where=np.array(dc_ffd.energy_history) > np.array(dc_ml.energy_history),
                           alpha=0.3, color='green', label='ML Savings')
            ax.set_xlabel('Time Step')
            ax.set_ylabel('Power (W)')
            ax.set_title(f'Energy Consumption Over Time - {scenario_name}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            safe_name = scenario_name.lower().replace(' ', '_')
            plt.savefig(f'{output_dir}/energy_{safe_name}.png', dpi=300, bbox_inches='tight')
            print(f"✓ Energy plot saved to {output_dir}/energy_{safe_name}.png")
            plt.close()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("ML-ENHANCED VM CONSOLIDATION TESTING FRAMEWORK")
    print("="*70)
    
    # Configuration
    NUM_HOSTS = 5
    HOST_CPU = 100
    NUM_VMS = 10
    VM_CPUS = [20, 30, 25, 15] * 3  # Total 12 VMs to fill 10 slots + extras
    NUM_STEPS = 100
    CONSOLIDATION_INTERVAL = 10
    
    # Run experiments
    runner = ExperimentRunner(
        num_hosts=NUM_HOSTS,
        host_cpu=HOST_CPU,
        num_vms=NUM_VMS,
        vm_cpus=VM_CPUS,
        num_steps=NUM_STEPS,
        consolidation_interval=CONSOLIDATION_INTERVAL
    )
    
    # Run all three scenarios
    results = runner.run_all_scenarios()
    
    # Generate and print report
    report = runner.generate_report()
    print("\n" + report)
    
    # Save results
    output_dir = runner.save_results()
    
    # Generate plots
    runner.plot_results(output_dir)
    
    print("\n" + "="*70)
    print("✓ TESTING COMPLETE")
    print("="*70)
    print(f"\nAll results saved to: {output_dir}/")
    print("\nNext steps:")
    print("1. Review results.json for raw data")
    print("2. Check report.txt for detailed analysis")
    print("3. View comparison plots in PNG format")
    print("4. Update your paper with these results!")