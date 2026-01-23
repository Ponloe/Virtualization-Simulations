"""
Quick runner script for ML Consolidation Testing
Simply run: python run_experiments.py
"""

from ml_consolidation_testing import ExperimentRunner
import sys

def main():
    print("\n" + "="*70)
    print("QUICK START: ML-Enhanced VM Consolidation Testing")
    print("="*70 + "\n")
    
    print("Configuration:")
    print("  - Hosts: 10")
    print("  - Host CPU Capacity: 200 units")
    print("  - VMs: 25")
    print("  - Simulation Steps: 300")
    print("  - Consolidation Interval: 8 steps\n")
    
    print("Starting experiments...")
    print("(This may take 30-60 seconds depending on your system)\n")
    
    try:
        # Create experiment runner with default configuration
        runner = ExperimentRunner(
            num_hosts=10,              
            host_cpu=200,              
            num_vms=25,                # Increased from 20
            vm_cpus=[15, 25, 35, 45, 55, 65],  # More variety
            num_steps=300,             # Longer simulation (from 200)
            consolidation_interval=8   # More frequent (from 5)
        )
        
        # Run all scenarios
        results = runner.run_all_scenarios()
        
        # Generate report
        print("\n" + "="*70)
        report = runner.generate_report()
        print(report)
        
        # Save results
        output_dir = runner.save_results()
        
        # Generate plots
        print("\nGenerating plots...")
        runner.plot_results(output_dir)
        
        print("\n" + "="*70)
        print("✓ TESTING COMPLETE!")
        print("="*70)
        
        print(f"\nResults Location: {output_dir}/")
        print("\nGenerated Files:")
        print("  1. results.json    - Raw numerical data")
        print("  2. report.txt      - Detailed text report")
        print("  3. comparison.png  - Comparison charts")
        print("  4. energy_*.png    - Energy plots per scenario")
        
        print("\nNext Steps:")
        print("  1. Open results/report.txt to see the analysis")
        print("  2. Open results/comparison.png to view charts")
        print("  3. Use results.json to update your paper tables")
        print("  4. See PROJECT-STRUCTURE.md for detailed guidance")
        
        return 0
        
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        print("\nTroubleshooting:")
        print("  1. Make sure numpy is installed: pip install numpy matplotlib")
        print("  2. Ensure ml_consolidation_testing.py is in the same folder")
        print("  3. Check that Python version is 3.7 or higher")
        return 1

if __name__ == "__main__":
    sys.exit(main())