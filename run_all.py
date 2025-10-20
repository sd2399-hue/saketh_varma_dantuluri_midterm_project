import typer
import pandas as pd
import os
import sys
from pathlib import Path
from tabulate import tabulate

# Import from src folder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from io_utils import load_transactions, one_hot_encode, ensure_dir, dataset_name
import brute_force
import apriori_lib
import fpgrowth_lib

app = typer.Typer()

def get_available_datasets(data_dir="data"):
    if not os.path.exists(data_dir):
        return []
    return sorted([f[:-4] for f in os.listdir(data_dir) if f.endswith('.csv')])

@app.command()
def main(
    dataset: str = typer.Option(None, help="Dataset name (without .csv)"),
    minsup: float = typer.Option(None, help="Minimum support (0-1)"),
    minconf: float = typer.Option(None, help="Minimum confidence (0-1)")
):
    
    if dataset is None or minsup is None or minconf is None:
        available = get_available_datasets("data")
        
        if not available:
            print("Error: No datasets found in 'data' directory.")
            sys.exit(1)
        
        print("\nAvailable Datasets:")
        for i, ds in enumerate(available, 1):
            print(f"  {i}. {ds}")
        
        while True:
            try:
                choice = int(input(f"\nSelect dataset (1-{len(available)}): "))
                if 1 <= choice <= len(available):
                    dataset = available[choice - 1]
                    break
                print("Invalid choice. Try again.")
            except ValueError:
                print("Please enter a number.")
        
        while True:
            try:
                minsup = float(input("Enter minimum support (0-1): "))
                if 0 <= minsup <= 1:
                    break
                print("Support must be between 0 and 1.")
            except ValueError:
                print("Please enter a valid number.")
        
        while True:
            try:
                minconf = float(input("Enter minimum confidence (0-1): "))
                if 0 <= minconf <= 1:
                    break
                print("Confidence must be between 0 and 1.")
            except ValueError:
                print("Please enter a valid number.")
    
    if not (0 <= minsup <= 1 and 0 <= minconf <= 1):
        print("Error: Support and confidence must be between 0 and 1.")
        sys.exit(1)
    
    csv_path = f"data/{dataset}.csv"
    if not os.path.exists(csv_path):
        print(f"Error: Dataset file {csv_path} not found.")
        sys.exit(1)
    
    print(f"\nLoading transactions from {csv_path}...")
    try:
        tx = load_transactions(csv_path)
        if not tx:
            print("Error: No transactions loaded.")
            sys.exit(1)
        print(f"✓ Loaded {len(tx)} transactions\n")
    except Exception as e:
        print(f"Error loading transactions: {e}")
        sys.exit(1)
    
    df = one_hot_encode(tx)
    
    name = dataset_name(csv_path)
    outdir = f"outputs/{name}"
    ensure_dir(outdir)
    
    print("="*70)
    print(f"  Running Algorithms (minsup={minsup}, minconf={minconf})")
    print("="*70)
    
    results = []
    
    print("\n▶ [1/3] BRUTE FORCE")
    print("-" * 70)
    try:
        fi_bf, rules_bf, t_bf = brute_force.run(tx, minsup, minconf)
        print(f"✓ Completed in {t_bf:.4f}s")
        print(f"  Found {len(fi_bf)} frequent itemsets and {len(rules_bf)} rules")
        
        fi_bf.to_csv(f"{outdir}/brute_force_itemsets.csv", index=False)
        rules_bf.to_csv(f"{outdir}/brute_force_rules.csv", index=False)
        
        print("\n  Frequent Itemsets (top 10):")
        print(tabulate(fi_bf.head(10), headers='keys', tablefmt='grid', showindex=False))
        
        if len(rules_bf) > 0:
            print("\n  Association Rules (top 10):")
            print(tabulate(rules_bf.head(10), headers='keys', tablefmt='grid', showindex=False))
        else:
            print("\n  (No association rules found)")
        
        results.append(("Brute Force", t_bf))
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    print("\n▶ [2/3] APRIORI")
    print("-" * 70)
    try:
        fi_ap, rules_ap, t_ap = apriori_lib.run(df, minsup, minconf)
        print(f"✓ Completed in {t_ap:.4f}s")
        print(f"  Found {len(fi_ap)} frequent itemsets and {len(rules_ap)} rules")
        
        fi_ap.to_csv(f"{outdir}/apriori_itemsets.csv", index=False)
        rules_ap.to_csv(f"{outdir}/apriori_rules.csv", index=False)
        
        print("\n  Frequent Itemsets (top 10):")
        print(tabulate(fi_ap.head(10), headers='keys', tablefmt='grid', showindex=False))
        
        if len(rules_ap) > 0:
            print("\n  Association Rules (top 10):")
            print(tabulate(rules_ap.head(10), headers='keys', tablefmt='grid', showindex=False))
        else:
            print("\n  (No association rules found)")
        
        results.append(("Apriori", t_ap))
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    print("\n▶ [3/3] FP-GROWTH")
    print("-" * 70)
    try:
        fi_fp, rules_fp, t_fp = fpgrowth_lib.run(df, minsup, minconf)
        print(f"✓ Completed in {t_fp:.4f}s")
        print(f"  Found {len(fi_fp)} frequent itemsets and {len(rules_fp)} rules")
        
        fi_fp.to_csv(f"{outdir}/fpgrowth_itemsets.csv", index=False)
        rules_fp.to_csv(f"{outdir}/fpgrowth_rules.csv", index=False)
        
        print("\n  Frequent Itemsets (top 10):")
        print(tabulate(fi_fp.head(10), headers='keys', tablefmt='grid', showindex=False))
        
        if len(rules_fp) > 0:
            print("\n  Association Rules (top 10):")
            print(tabulate(rules_fp.head(10), headers='keys', tablefmt='grid', showindex=False))
        else:
            print("\n  (No association rules found)")
        
        results.append(("FP-Growth", t_fp))
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    print("\n" + "="*70)
    print("  ⏱️  Timing Summary")
    print("="*70)
    summary = pd.DataFrame(results, columns=["Algorithm", "Time (s)"])
    print(tabulate(summary, headers='keys', tablefmt='grid', showindex=False))
    summary.to_csv(f"{outdir}/timings.csv", index=False)
    
    print("\n" + "="*70)
    print("  ✓ Results Verification")
    print("="*70)
    
    # Convert to comparable format (both have 'itemsets' column from mlxtend)
    # For Brute Force, we need to convert 'itemset' to frozenset
    bf_itemsets_set = set(frozenset(item) if isinstance(item, tuple) else item for item in fi_bf['itemset'])
    ap_itemsets_set = set(fi_ap['itemsets'])
    fp_itemsets_set = set(fi_fp['itemsets'])
    
    bf_ap_match = bf_itemsets_set == ap_itemsets_set
    bf_fp_match = bf_itemsets_set == fp_itemsets_set
    
    print(f"\nBrute Force ↔ Apriori:    {'✓ MATCH' if bf_ap_match else '✗ MISMATCH'} ({len(bf_itemsets_set)} itemsets)")
    print(f"Brute Force ↔ FP-Growth:  {'✓ MATCH' if bf_fp_match else '✗ MISMATCH'} ({len(bf_itemsets_set)} itemsets)")
    
    # Check rules
    bf_rules_count = len(rules_bf)
    ap_rules_count = len(rules_ap)
    fp_rules_count = len(rules_fp)
    
    rules_match = (bf_rules_count == ap_rules_count == fp_rules_count)
    
    print(f"\nBrute Force ↔ Apriori:    {'✓ MATCH' if (bf_rules_count == ap_rules_count) else '✗ MISMATCH'} ({bf_rules_count} rules)")
    print(f"Brute Force ↔ FP-Growth:  {'✓ MATCH' if (bf_rules_count == fp_rules_count) else '✗ MISMATCH'} ({bf_rules_count} rules)")
    
    print("\n" + "="*70)
    print("✓ Analysis complete! Results saved to:", outdir)
    print("="*70 + "\n")

if __name__ == "__main__":
    app()