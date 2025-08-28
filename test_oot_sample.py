#!/usr/bin/env python3
"""
Quick test script for out-of-time validation with sample data
"""

import os
import sys
sys.path.append('src')  # Add src to path for imports

import pandas as pd
import numpy as np
from out_of_time_tester import run_out_of_time_validation

def create_sample_dataset():
    """Create a small sample from the main dataset for testing"""
    print("🔧 Creating sample dataset for testing...")
    
    # Load main dataset
    df_main = pd.read_csv("data/2023_Dec_database.csv")
    
    # Take sample of 100 accounts (should be ~1000-2000 records)
    sample_accounts = df_main['cc_account_id'].unique()[:100]
    df_sample = df_main[df_main['cc_account_id'].isin(sample_accounts)].copy()
    
    # Save sample
    sample_path = "data/sample_2023_Dec.csv"
    df_sample.to_csv(sample_path, index=False)
    
    print(f"✅ Sample created: {len(df_sample):,} records from {len(sample_accounts)} accounts")
    print(f"   Saved to: {sample_path}")
    
    return sample_path

def test_oot_validation():
    """Test out-of-time validation on sample data"""
    
    # Create sample dataset
    sample_path = create_sample_dataset()
    
    try:
        print(f"\n🚀 Testing out-of-time validation on sample dataset...")
        results, predictions_df = run_out_of_time_validation(sample_path)
        print("✅ Sample test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Sample test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_oot_validation()
    if success:
        print("\n🎯 Sample test passed! Ready to run on full dataset.")
    else:
        print("\n⚠️  Sample test failed. Fix issues before running on full dataset.")
