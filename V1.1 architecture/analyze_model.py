"""
Advanced Analysis and Improvement Recommendations
for WGD IoT Gesture Recognition Model
"""

import os
from pathlib import Path
from collections import Counter
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / 'datasets'

def analyze_data_balance():
    """Analyze gesture class distribution."""
    print("=" * 70)
    print("DATA BALANCE ANALYSIS")
    print("=" * 70)
    
    gesture_counts = {}
    total_samples = 0
    
    for gesture_label in sorted(os.listdir(DATASET_PATH)):
        label_path = DATASET_PATH / gesture_label / 'gestures'
        if not label_path.is_dir():
            continue
        
        count = len([f for f in os.listdir(label_path) if f.endswith('.csv')])
        gesture_counts[gesture_label] = count
        total_samples += count
    
    print(f"\nTotal Samples (raw gesture files): {total_samples}")
    print(f"Number of Gesture Classes: {len(gesture_counts)}")
    print("\nSamples per Class:")
    
    min_count = float('inf')
    max_count = 0
    
    for label in sorted(gesture_counts.keys()):
        count = gesture_counts[label]
        min_count = min(min_count, count)
        max_count = max(max_count, count)
        pct = (count / total_samples * 100) if total_samples > 0 else 0
        print(f"  {label:20s}: {count:3d} samples ({pct:5.1f}%)")
    
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    print(f"\nData Imbalance Ratio (max/min): {imbalance_ratio:.2f}x")
    print(f"Min class: {min_count} samples | Max class: {max_count} samples")
    
    # Data quality assessment
    if imbalance_ratio > 1.5:
        print("  ⚠️  SIGNIFICANT IMBALANCE DETECTED")
    elif imbalance_ratio > 1.2:
        print("  ⚠️  Mild imbalance - may affect model fairness")
    else:
        print("  ✓ Well-balanced dataset")
    
    return gesture_counts, total_samples


def assess_accuracy_type(total_samples, num_classes):
    """Determine if 91% is likely training or test accuracy."""
    print("\n" + "=" * 70)
    print("ACCURACY TYPE ASSESSMENT")
    print("=" * 70)
    
    min_needed_per_class = 2
    min_total_needed = 2 * num_classes
    
    print(f"\nReport Conditions (from train_model.py):")
    print(f"  - Training Accuracy: if min samples per class < 2 OR total < {min_total_needed}")
    print(f"  - Holdout Accuracy:  if min samples per class >= 2 AND total >= {min_total_needed}")
    print(f"\nYour Dataset: {total_samples} total samples, {num_classes} classes")
    
    if total_samples >= min_total_needed:
        print(f"  ✓ 91% is likely HOLDOUT (TEST) ACCURACY (80/20 split)")
        print(f"    - Train set: ~{int(total_samples * 0.8)} samples")
        print(f"    - Test set:  ~{int(total_samples * 0.2)} samples")
        return "holdout"
    else:
        print(f"  ⚠️  91% is likely TRAINING ACCURACY (no separate test set)")
        print(f"    - No generalization guarantee!")
        return "training"


def identify_data_issues(gesture_counts, total_samples):
    """Identify quality issues in the dataset."""
    print("\n" + "=" * 70)
    print("POTENTIAL DATA ISSUES")
    print("=" * 70)
    
    issues = []
    
    # Issue 1: Insufficient samples
    if total_samples < 200:
        issues.append(f"❌ Small dataset ({total_samples} samples) - prone to overfitting")
    elif total_samples < 500:
        issues.append(f"⚠️  Moderate dataset ({total_samples} samples) - may need more data")
    else:
        issues.append(f"✓ Sufficient dataset size ({total_samples} samples)")
    
    # Issue 2: Class imbalance
    counts = [c for c in gesture_counts.values() if c > 0]
    if len(counts) > 1:
        imbalance_ratio = max(counts) / min(counts)
        if imbalance_ratio > 2.0:
            issues.append(f"❌ Severe class imbalance ({imbalance_ratio:.1f}x) - collect more data for minority classes")
        elif imbalance_ratio > 1.5:
            issues.append(f"⚠️  Moderate class imbalance ({imbalance_ratio:.1f}x) - consider data augmentation")
    
    # Issue 3: Too few classes
    if len(gesture_counts) < 3:
        issues.append("❌ Too few gesture classes - add more gesture types")
    
    print("\nIssues Found:")
    for issue in issues:
        print(f"  {issue}")
    
    return issues


def recommend_improvements(gesture_counts, total_samples, accuracy_type):
    """Provide specific improvement recommendations."""
    print("\n" + "=" * 70)
    print("ACCURACY IMPROVEMENT RECOMMENDATIONS")
    print("=" * 70)
    
    recommendations = []
    
    # Recommendation 1: More data
    if total_samples < 1000:
        recommendations.append({
            'priority': 'HIGH',
            'action': 'Collect more gesture samples',
            'details': f'Current: {total_samples} samples. Target: 1000+ samples (200+ per class)',
            'expected_impact': '+5-15% accuracy',
            'effort': 'Medium (data collection time)'
        })
    
    # Recommendation 2: Balance classes
    counts = [c for c in gesture_counts.values() if c > 0]
    if len(counts) > 1:
        imbalance_ratio = max(counts) / min(counts)
        if imbalance_ratio > 1.5:
            minority_class = min(gesture_counts, key=gesture_counts.get)
            recommendations.append({
                'priority': 'HIGH',
                'action': f'Balance {minority_class} class',
                'details': f'Has only {gesture_counts[minority_class]} samples vs {max(counts)} in largest class',
                'expected_impact': '+2-5% accuracy',
                'effort': 'Low (collect specific gestures)'
            })
    
    # Recommendation 3: Try different classifiers
    recommendations.append({
        'priority': 'MEDIUM',
        'action': 'Experiment with other classifiers',
        'details': 'Try Random Forest, SVM, or KNN instead of LDA',
        'expected_impact': '+1-10% accuracy',
        'effort': 'Low (modify train_model.py)'
    })
    
    # Recommendation 4: Feature engineering
    recommendations.append({
        'priority': 'MEDIUM',
        'action': 'Tune feature extraction',
        'details': 'Adjust baseline calibration method or add/remove features',
        'expected_impact': '+1-5% accuracy',
        'effort': 'Medium (code changes)'
    })
    
    # Recommendation 5: Hyperparameter tuning
    recommendations.append({
        'priority': 'LOW',
        'action': 'Tune LDA hyperparameters',
        'details': 'Try different solvers (lsqr, eigen) or shrinkage values',
        'expected_impact': '+0-3% accuracy',
        'effort': 'Low (parameter search)'
    })
    
    print("\nRecommended Actions (sorted by priority):")
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. [{rec['priority']}] {rec['action']}")
        print(f"   Details: {rec['details']}")
        print(f"   Expected Impact: {rec['expected_impact']}")
        print(f"   Effort: {rec['effort']}")
    
    return recommendations


def main():
    print("WGD IoT Gesture Recognition - Model Analysis & Improvement Plan")
    print("=" * 70)
    
    # Run analyses
    gesture_counts, total_samples = analyze_data_balance()
    accuracy_type = assess_accuracy_type(total_samples, len(gesture_counts))
    issues = identify_data_issues(gesture_counts, total_samples)
    recommendations = recommend_improvements(gesture_counts, total_samples, accuracy_type)
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Current Accuracy: 91% ({accuracy_type})")
    print(f"Dataset: {total_samples} samples, {len(gesture_counts)} classes")
    print(f"Issues Found: {len(issues)}")
    print(f"Recommendations: {len(recommendations)}")
    
    print("\nNext Steps:")
    print("1. Address HIGH priority recommendations first")
    print("2. Retrain model after changes")
    print("3. Compare new accuracy vs 91% baseline")


if __name__ == "__main__":
    main()