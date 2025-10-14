#!/usr/bin/env python
"""
Classifier for app_bag_of_words.txt using word histograms as features.
Uses 5-fold cross-validation to evaluate model performance.
"""

import os
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

def load_data(file_path):
    """Load data from app_bag_of_words.txt file."""
    texts = []
    labels = []
    
    with open(file_path, 'r') as f:
        for line in f:
            if line.strip():
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    text, label = parts
                    texts.append(text)
                    labels.append(int(label))
    
    return texts, labels

def extract_features(texts, binary=False):
    """
    Extract word histogram features from texts.
    
    Args:
        texts: List of text samples
        binary: If True, use binary indicators (word presence) instead of counts
    
    Returns:
        X: Feature matrix
        vectorizer: The fitted CountVectorizer
    """
    vectorizer = CountVectorizer(binary=binary)
    X = vectorizer.fit_transform(texts)
    return X, vectorizer

def train_and_evaluate(X, y, model_name='logistic'):
    """Train and evaluate a model using 5-fold cross-validation."""
    if model_name == 'logistic':
        model = LogisticRegression(max_iter=1000, class_weight='balanced')
    elif model_name == 'random_forest':
        model = RandomForestClassifier(n_estimators=100, class_weight='balanced')
    elif model_name == 'svm':
        model = SVC(kernel='linear', class_weight='balanced')
    else:
        raise ValueError(f"Unknown model: {model_name}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    fold_accuracy = []
    fold_precision = []
    fold_recall = []
    fold_f1 = []
    
    y_true_all = []
    y_pred_all = []
    
    for train_index, test_index in kf.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = [y[i] for i in train_index], [y[i] for i in test_index]
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)
        
        fold_accuracy.append(accuracy_score(y_test, y_pred))
        fold_precision.append(precision_score(y_test, y_pred, zero_division=0))
        fold_recall.append(recall_score(y_test, y_pred, zero_division=0))
        fold_f1.append(f1_score(y_test, y_pred, zero_division=0))
    
    return {
        'model': model,
        'accuracy': np.mean(fold_accuracy),
        'precision': np.mean(fold_precision),
        'recall': np.mean(fold_recall),
        'f1': np.mean(fold_f1),
        'fold_accuracy': fold_accuracy,
        'fold_precision': fold_precision,
        'fold_recall': fold_recall,
        'fold_f1': fold_f1,
        'y_true': y_true_all,
        'y_pred': y_pred_all
    }

def feature_importance(model, vectorizer, top_n=20):
    """Extract the feature importance from the model."""
    feature_names = vectorizer.get_feature_names_out()
    
    # Handle different model types appropriately
    if hasattr(model, 'coef_'):
        # For linear models like Logistic Regression and linear SVM
        if hasattr(model.coef_, 'toarray'):  # For sparse matrices
            importance = model.coef_.toarray()[0]
        else:  # For dense arrays
            importance = model.coef_[0]
    elif hasattr(model, 'feature_importances_'):
        # For tree-based models like Random Forest
        importance = model.feature_importances_
    else:
        return None
    
    # Create a DataFrame for importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    })
    
    # Sort by absolute importance
    feature_importance['abs_importance'] = np.abs(feature_importance['importance'])
    feature_importance = feature_importance.sort_values('abs_importance', ascending=False)
    
    return feature_importance.head(top_n)

def plot_feature_importance(importance_df, title):
    """Plot feature importance."""
    plt.figure(figsize=(12, 8))
    
    # Get top positive and negative features
    pos_features = importance_df[importance_df['importance'] > 0].head(10)
    neg_features = importance_df[importance_df['importance'] < 0].head(10)
    
    plt.subplot(2, 1, 1)
    # Fix: Assign color instead of palette
    sns.barplot(x='importance', y='feature', data=pos_features, color='#3498db')
    plt.title(f"Top Positive Features - {title}")
    plt.tight_layout()
    
    plt.subplot(2, 1, 2)
    # Fix: Assign color instead of palette
    sns.barplot(x='importance', y='feature', data=neg_features, color='#e74c3c')
    plt.title(f"Top Negative Features - {title}")
    plt.tight_layout()
    
    plt.savefig(f"feature_importance_{title.lower().replace(' ', '_')}.png")
    plt.close()

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Train and evaluate classifiers on word features")
    parser.add_argument("--binary", action="store_true", help="Use binary features (word presence) instead of counts")
    parser.add_argument("--input", type=str, default="app_bag_of_words.txt", help="Input file path")
    parser.add_argument("--models", type=str, default="logistic,random_forest,svm", 
                       help="Comma-separated list of models to train (logistic, random_forest, svm)")
    args = parser.parse_args()
    
    # Load data
    print("Loading data...")
    texts, labels = load_data(args.input)
    print(f"Loaded {len(texts)} samples with labels {Counter(labels)}")
    
    # Extract features - use binary flag from command line
    print(f"Extracting features (binary={args.binary})...")
    X, vectorizer = extract_features(texts, binary=args.binary)
    y = np.array(labels)
    
    # Get list of models to train
    models = args.models.split(",")
    results = {}
    
    for model_name in models:
        if model_name not in ['logistic', 'random_forest', 'svm']:
            print(f"Warning: Skipping unknown model '{model_name}'")
            continue
            
        print(f"\nTraining and evaluating {model_name} model...")
        result = train_and_evaluate(X, y, model_name)
        results[model_name] = result
        
        # Output feature representation type in metrics
        feature_type = "binary (presence)" if args.binary else "counts (frequency)"
        print(f"Feature type: {feature_type}")
        
        print(f"Average 5-fold CV metrics for {model_name}:")
        print(f"  Accuracy:  {result['accuracy']:.4f} (±{np.std(result['fold_accuracy']):.4f})")
        print(f"  Precision: {result['precision']:.4f} (±{np.std(result['fold_precision']):.4f})")
        print(f"  Recall:    {result['recall']:.4f} (±{np.std(result['fold_recall']):.4f})")
        print(f"  F1 Score:  {result['f1']:.4f} (±{np.std(result['fold_f1']):.4f})")
        
        print("\nClassification Report:")
        print(classification_report(result['y_true'], result['y_pred']))
        
        # Get feature importance
        importance = feature_importance(result['model'], vectorizer)
        if importance is not None:
            print("\nTop Features:")
            print(importance[['feature', 'importance']].head(10))
            
            # Include feature type in the plot title
            feature_suffix = "Binary" if args.binary else "Counts"
            plot_feature_importance(importance, f"{model_name.replace('_', ' ').title()} ({feature_suffix})")
    
    # Generate output file names with feature type suffix
    feature_suffix = "binary" if args.binary else "counts"
    csv_output = f"model_comparison_{feature_suffix}.csv"
    plot_output = f"model_comparison_{feature_suffix}.png"
    
    # Comparative analysis
    print("\nComparative Analysis:")
    comparison = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [results[m]['accuracy'] for m in results],
        'Precision': [results[m]['precision'] for m in results],
        'Recall': [results[m]['recall'] for m in results],
        'F1 Score': [results[m]['f1'] for m in results]
    })
    print(comparison)
    
    # Save comparison to CSV
    comparison.to_csv(csv_output, index=False)
    print(f"Saved comparison to {csv_output}")
    
    # Plot comparison
    plt.figure(figsize=(12, 6))
    comparison_melted = pd.melt(comparison, id_vars=['Model'], 
                              var_name='Metric', value_name='Score')
    sns.barplot(x='Model', y='Score', hue='Metric', data=comparison_melted)
    plt.title(f'Model Comparison ({feature_suffix.capitalize()} Features)')
    plt.ylim(0, 1)
    plt.savefig(plot_output)
    plt.close()
    print(f"Saved comparison plot to {plot_output}")
    
    # Find best model
    if results:
        best_model_name = list(results.keys())[np.argmax([results[m]['f1'] for m in results])]
        print(f"\nBest model based on F1 score: {best_model_name}")
    
    return results

if __name__ == "__main__":
    main()