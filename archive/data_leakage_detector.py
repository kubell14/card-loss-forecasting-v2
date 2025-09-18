import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class DataLeakageDetector:
    """Comprehensive data leakage detection for time series models"""
    
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.results = {}
    
    def print_section(self, title, level=1):
        """Print formatted section headers"""
        if not self.verbose:
            return
            
        if level == 1:
            print(f"\n{'='*60}")
            print(f"🔍 {title}")
            print("="*60)
        else:
            print(f"\n{'-'*40}")
            print(f"{title}")
            print("-"*40)
    
    def feature_target_correlation_test(self, df_train, feature_cols, target_col="risk_stage_num"):
        """Test 1: Check feature-target correlations"""
        self.print_section("FEATURE-TARGET CORRELATION ANALYSIS")
        
        correlations = []
        high_corr_features = []
        
        for feature in feature_cols:
            if feature in df_train.columns:
                try:
                    corr = df_train[feature].corr(df_train[target_col])
                    if not np.isnan(corr):
                        correlations.append((feature, abs(corr)))
                        if abs(corr) > 0.7:
                            high_corr_features.append((feature, abs(corr)))
                except:
                    continue
        
        # Sort by correlation strength
        correlations.sort(key=lambda x: x[1], reverse=True)
        
        if self.verbose:
            print("Top 15 feature-target correlations:")
            for i, (feature, corr) in enumerate(correlations[:15]):
                if corr > 0.9:
                    print(f"  🚨 {feature}: {corr:.4f} (EXTREMELY HIGH - SUSPICIOUS!)")
                elif corr > 0.7:
                    print(f"  ⚠️  {feature}: {corr:.4f} (HIGH)")
                elif corr > 0.5:
                    print(f"  📊 {feature}: {corr:.4f} (MODERATE)")
                else:
                    print(f"  ✅ {feature}: {corr:.4f}")
        
        self.results['high_correlation_features'] = high_corr_features
        return high_corr_features
    
    def perfect_predictor_test(self, df_train, feature_cols, target_col="risk_stage_num", max_features=20):
        """Test 2: Check if single features can perfectly predict target"""
        self.print_section("PERFECT PREDICTOR TEST", level=2)
        
        X = df_train[feature_cols].fillna(0)
        y = df_train[target_col]
        
        perfect_features = []
        very_high_features = []
        
        for feature in feature_cols[:max_features]:
            if feature in df_train.columns:
                try:
                    # Test with simple decision tree
                    dt = DecisionTreeClassifier(max_depth=5, random_state=42)
                    dt.fit(X[[feature]], y)
                    pred = dt.predict(X[[feature]])
                    acc = accuracy_score(y, pred)
                    
                    if acc > 0.95:
                        perfect_features.append((feature, acc))
                        if self.verbose:
                            print(f"  🚨 {feature}: {acc:.4f} accuracy (PERFECT PREDICTOR!)")
                    elif acc > 0.85:
                        very_high_features.append((feature, acc))
                        if self.verbose:
                            print(f"  ⚠️  {feature}: {acc:.4f} accuracy (VERY HIGH)")
                    elif acc > 0.7:
                        if self.verbose:
                            print(f"  📊 {feature}: {acc:.4f} accuracy (HIGH)")
                except:
                    continue
        
        if perfect_features and self.verbose:
            print(f"\n🚨 CRITICAL: Found {len(perfect_features)} perfect predictor features!")
            print("This strongly indicates data leakage.")
        elif very_high_features and self.verbose:
            print(f"\n⚠️  WARNING: Found {len(very_high_features)} very high accuracy features.")
            print("This could indicate data leakage.")
        elif self.verbose:
            print("✅ No perfect predictor features found.")
        
        self.results['perfect_predictor_features'] = perfect_features
        self.results['very_high_accuracy_features'] = very_high_features
        return perfect_features, very_high_features
    
    def target_leakage_test(self, df_train, feature_cols, target_col="risk_stage_num"):
        """Test 3: Check if features contain target information directly"""
        self.print_section("DIRECT TARGET LEAKAGE TEST", level=2)
        
        target_values = set(df_train[target_col].unique())
        leaky_features = []
        
        for feature in feature_cols:
            if feature in df_train.columns:
                try:
                    feature_values = set(df_train[feature].dropna().unique())
                    
                    # Check if feature values exactly match target values
                    if target_values.issubset(feature_values) and len(target_values) <= len(feature_values) <= len(target_values) + 2:
                        # Allow small tolerance for floating point precision
                        if any(abs(fv - tv) < 1e-10 for fv in feature_values for tv in target_values):
                            leaky_features.append(feature)
                            if self.verbose:
                                print(f"  🚨 {feature}: Contains values matching target!")
                except:
                    continue
        
        if leaky_features and self.verbose:
            print(f"\n🚨 CRITICAL: Found {len(leaky_features)} features with direct target leakage!")
        elif self.verbose:
            print("✅ No direct target leakage detected.")
        
        self.results['direct_leakage_features'] = leaky_features
        return leaky_features
    
    def temporal_consistency_test(self, df_train, feature_cols, account_col="cc_account_id", 
                                time_col="Month on Book", sample_accounts=50):
        """Test 4: Check temporal consistency"""
        self.print_section("TEMPORAL CONSISTENCY TEST", level=2)
        
        temporal_violations = []
        
        sample_accounts_list = df_train[account_col].unique()[:sample_accounts]
        
        for feature in feature_cols[:15]:  # Test top 15 features
            if feature in df_train.columns:
                violations = 0
                total_checks = 0
                
                for account in sample_accounts_list:
                    account_data = df_train[df_train[account_col] == account].sort_values(time_col)
                    
                    if len(account_data) > 1:
                        feature_values = account_data[feature].values
                        
                        for i in range(1, len(feature_values)):
                            total_checks += 1
                            
                            # Check for impossible decreases in cumulative features
                            if any(keyword in feature.lower() for keyword in ['total_', 'cumsum', 'count', 'deterioration']):
                                if feature_values[i] < feature_values[i-1] - 1e-6:
                                    violations += 1
                
                if violations > 0:
                    temporal_violations.append((feature, violations, total_checks))
                    if self.verbose:
                        violation_rate = violations / total_checks * 100
                        print(f"  ⚠️  {feature}: {violations}/{total_checks} violations ({violation_rate:.1f}%)")
        
        if temporal_violations and self.verbose:
            print(f"\n⚠️  Found temporal violations in {len(temporal_violations)} features")
        elif self.verbose:
            print("✅ No obvious temporal violations detected.")
        
        self.results['temporal_violations'] = temporal_violations
        return temporal_violations
    
    def class_distribution_test(self, y_train, y_val, stage_names):
        """Test 5: Check class distribution consistency"""
        self.print_section("CLASS DISTRIBUTION TEST", level=2)
        
        # Flatten sequences for analysis
        y_train_flat = y_train.reshape(-1, y_train.shape[-1]).argmax(axis=1)
        y_val_flat = y_val.reshape(-1, y_val.shape[-1]).argmax(axis=1)
        
        train_dist = np.bincount(y_train_flat, minlength=len(stage_names))
        val_dist = np.bincount(y_val_flat, minlength=len(stage_names))
        
        large_differences = []
        
        if self.verbose:
            print("Class distribution comparison:")
            
        for i, stage in enumerate(stage_names):
            train_pct = train_dist[i] / train_dist.sum() * 100
            val_pct = val_dist[i] / val_dist.sum() * 100
            diff = abs(train_pct - val_pct)
            
            if diff > 20:
                large_differences.append((stage, train_pct, val_pct, diff))
                if self.verbose:
                    print(f"  ⚠️  {stage}: Train {train_pct:.1f}%, Val {val_pct:.1f}% (diff: {diff:.1f}%)")
            elif self.verbose:
                print(f"  ✅ {stage}: Train {train_pct:.1f}%, Val {val_pct:.1f}%")
        
        self.results['class_distribution_issues'] = large_differences
        return large_differences
    
    def random_feature_test(self, df_train, df_val, feature_cols, target_col="risk_stage_num", 
                          seq_length=12, n_stages=4):
        """Test 6: Test with random features"""
        self.print_section("RANDOM FEATURE TEST", level=2)
        
        if self.verbose:
            print("Replacing all features with random noise...")
        
        # Create random versions of the data
        np.random.seed(42)
        df_train_random = df_train.copy()
        df_val_random = df_val.copy()
        
        for feature in feature_cols:
            if feature in df_train.columns:
                df_train_random[feature] = np.random.normal(0, 1, len(df_train))
                df_val_random[feature] = np.random.normal(0, 1, len(df_val))
        
        # Quick test with Random Forest
        try:
            X_train_random = df_train_random[feature_cols].fillna(0)
            y_train_random = df_train_random[target_col]
            X_val_random = df_val_random[feature_cols].fillna(0)
            y_val_random = df_val_random[target_col]
            
            rf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
            rf.fit(X_train_random, y_train_random)
            
            train_acc = rf.score(X_train_random, y_train_random)
            val_acc = rf.score(X_val_random, y_val_random)
            
            if self.verbose:
                print(f"Random Forest with random features:")
                print(f"  Training accuracy: {train_acc:.4f}")
                print(f"  Validation accuracy: {val_acc:.4f}")
                
                random_baseline = 1.0 / n_stages
                print(f"  Random baseline: {random_baseline:.4f}")
                
                if val_acc > random_baseline * 2:
                    print(f"  🚨 SUSPICIOUS: Accuracy too high for random features!")
                else:
                    print(f"  ✅ Performance close to random baseline")
            
            self.results['random_feature_accuracy'] = {
                'train': train_acc,
                'val': val_acc,
                'baseline': random_baseline
            }
            
        except Exception as e:
            if self.verbose:
                print(f"Random feature test failed: {e}")
            self.results['random_feature_accuracy'] = None
    
    def comprehensive_report(self):
        """Generate comprehensive report"""
        self.print_section("COMPREHENSIVE DATA LEAKAGE REPORT")
        
        leakage_score = 0
        max_score = 6
        
        # Score each test
        if len(self.results.get('perfect_predictor_features', [])) > 0:
            leakage_score += 2
            print("🚨 CRITICAL: Perfect predictor features found (+2)")
        
        if len(self.results.get('direct_leakage_features', [])) > 0:
            leakage_score += 2
            print("🚨 CRITICAL: Direct target leakage found (+2)")
        
        if len(self.results.get('high_correlation_features', [])) > 3:
            leakage_score += 1
            print("⚠️  WARNING: Many high correlation features (+1)")
        
        if len(self.results.get('temporal_violations', [])) > 2:
            leakage_score += 0.5
            print("⚠️  WARNING: Multiple temporal violations (+0.5)")
        
        if len(self.results.get('class_distribution_issues', [])) > 1:
            leakage_score += 0.5
            print("⚠️  WARNING: Class distribution issues (+0.5)")
        
        random_acc = self.results.get('random_feature_accuracy')
        if random_acc and random_acc['val'] > random_acc['baseline'] * 2:
            leakage_score += 1
            print("🚨 CRITICAL: High accuracy with random features (+1)")
        
        print(f"\n{'='*60}")
        print(f"LEAKAGE RISK SCORE: {leakage_score:.1f} / {max_score}")
        
        if leakage_score >= 3:
            print("🚨 HIGH RISK: Very likely data leakage present!")
            print("Recommendation: Fix identified issues before proceeding")
        elif leakage_score >= 1.5:
            print("⚠️  MEDIUM RISK: Possible data leakage")
            print("Recommendation: Investigate flagged features")
        else:
            print("✅ LOW RISK: No obvious data leakage detected")
            print("Recommendation: Results may be legitimate")
        
        print("="*60)
        
        return leakage_score
    
    def run_all_tests(self, df_train, df_val, feature_cols, y_train, y_val, stage_names, 
                     target_col="risk_stage_num"):
        """Run all data leakage tests"""
        self.print_section("DATA LEAKAGE DETECTION SUITE")
        
        # Run all tests
        self.feature_target_correlation_test(df_train, feature_cols, target_col)
        self.perfect_predictor_test(df_train, feature_cols, target_col)
        self.target_leakage_test(df_train, feature_cols, target_col)
        self.temporal_consistency_test(df_train, feature_cols)
        self.class_distribution_test(y_train, y_val, stage_names)
        self.random_feature_test(df_train, df_val, feature_cols, target_col, 
                               seq_length=y_train.shape[1], n_stages=len(stage_names))
        
        # Generate final report
        final_score = self.comprehensive_report()
        
        return self.results, final_score

def run_leakage_detection(df_train, df_val, feature_cols, y_train, y_val, stage_names, 
                         target_col="risk_stage_num", verbose=True):
    """Convenience function to run all leakage detection tests"""
    detector = DataLeakageDetector(verbose=verbose)
    results, score = detector.run_all_tests(df_train, df_val, feature_cols, y_train, y_val, 
                                          stage_names, target_col)
    return results, score