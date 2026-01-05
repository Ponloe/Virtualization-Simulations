import numpy as np
import matplotlib.pyplot as plt

class VM:
    def __init__(self, id, max_cpu):
        self.id = id
        self.max_cpu = max_cpu  # Allocated CPU
        self.usage_history = []  # To track dynamic usage

    def get_current_usage(self, step):
        # Simulate dynamic workload: sine wave + noise for variability
        base = self.max_cpu * (0.5 + 0.3 * np.sin(step / 10))  # Periodic fluctuation
        noise = np.random.uniform(-0.1 * self.max_cpu, 0.1 * self.max_cpu)
        usage = max(0, min(self.max_cpu, base + noise))
        self.usage_history.append(usage)
        return usage

class Host:
    def __init__(self, id, cpu_capacity):
        self.id = id
        self.cpu_capacity = cpu_capacity
        self.vms = []  # List of VMs on this host
        self.utilization_history = []

    def get_current_utilization(self, step):
        total_usage = sum(vm.get_current_usage(step) for vm in self.vms)
        util = total_usage / self.cpu_capacity if self.cpu_capacity > 0 else 0
        self.utilization_history.append(util)
        return util

    def add_vm(self, vm):
        if self.get_allocated_cpu() + vm.max_cpu <= self.cpu_capacity * 1.2:  # Allow 20% overcommit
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
        # Simple energy model: idle power + load-dependent
        return 100 + 200 * (util ** 2)  # Watts

class Datacenter:  # This is your Control Plane
    def __init__(self, num_hosts=5, host_cpu=100, num_vms=10, vm_cpus=[10, 20, 15, 25, 30]*2):
        self.hosts = [Host(i, host_cpu) for i in range(num_hosts)]
        self.vms = [VM(i, vm_cpus[i % len(vm_cpus)]) for i in range(num_vms)]
        self._initial_placement()  # Start with random placement
        self.energy_history = []
        self.migration_count = 0
        self.overload_events = 0

    def _initial_placement(self):
        # Randomly assign VMs to hosts
        np.random.shuffle(self.vms)
        for vm in self.vms:
            for host in self.hosts:
                if host.add_vm(vm):
                    break

    def run_step(self, step):
        # Update utilizations
        total_energy = 0
        for host in self.hosts:
            util = host.get_current_utilization(step)
            if util > 1.0:  # Overcommit risk triggered (actual usage > capacity)
                self.overload_events += 1
            total_energy += host.get_power_consumption(util) if len(host.vms) > 0 else 0  # Idle hosts consume 0
        self.energy_history.append(total_energy)

        # Periodic consolidation (default control plane logic)
        if step % 10 == 0:  # Every 10 steps
            self.consolidate()

    def consolidate(self):
        # Step 1: Detect underloaded hosts (<20% util) and overloaded (>80%)
        underloaded = [h for h in self.hosts if h.get_current_utilization(0) < 0.2 and len(h.vms) > 0]
        overloaded = [h for h in self.hosts if h.get_current_utilization(0) > 0.8]

        # Step 2: Migrate from overloaded first
        for host in overloaded + underloaded:
            vms_to_migrate = sorted(host.vms, key=lambda v: v.max_cpu, reverse=True)  # Largest first for FFD
            for vm in vms_to_migrate:
                if self._migrate_vm(vm, host):
                    self.migration_count += 1

        # Step 3: Power down empty hosts (simulated by ignoring their energy)

    def _migrate_vm(self, vm, source_host):
        # First-Fit Decreasing: Find first host that can take the VM
        candidates = sorted([h for h in self.hosts if h != source_host], key=lambda h: h.get_allocated_cpu(), reverse=True)
        for target in candidates:
            if target.add_vm(vm):
                source_host.remove_vm(vm)
                return True
        return False  # No migration if no fit

# Example Simulation Run
dc = Datacenter(num_hosts=3, host_cpu=100, num_vms=8, vm_cpus=[20, 30, 25, 15]*2)
steps = 50
for step in range(steps):
    dc.run_step(step)

# Results
print(f"Total Energy Consumed: {sum(dc.energy_history):.2f} Wh")
print(f"Migrations: {dc.migration_count}")
print(f"Overload Events: {dc.overload_events}")

# Plot Utilization and Energy
fig, ax = plt.subplots(2, 1, figsize=(10, 8))
for host in dc.hosts:
    ax[0].plot(host.utilization_history, label=f'Host {host.id}')
ax[0].set_title('Host CPU Utilization Over Time')
ax[0].set_ylabel('Utilization')
ax[0].legend()

ax[1].plot(dc.energy_history)
ax[1].set_title('Total Energy Consumption Over Time')
ax[1].set_ylabel('Power (W)')
plt.show()