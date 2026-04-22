import numpy as np
import os
import sys
import random
from deap import base, creator, tools, algorithms
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score
import joblib

# Add parent directory to path to import config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from backend.config import MODEL_DIR

def run_ga_optimizer():
    print("Running Genetic Algorithm for Feature Selection...")
    
    # Load processed data
    processed_dir = os.path.join(MODEL_DIR, 'processed')
    X_train = np.load(os.path.join(processed_dir, 'X_train.npy'))
    y_train = np.load(os.path.join(processed_dir, 'y_train.npy'))
    
    num_features = X_train.shape[1]
    
    # GA Setup
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, num_features)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    
    def evalOneMax(individual):
        # Select features based on individual binary mask
        mask = [bool(bit) for bit in individual]
        if sum(mask) == 0:
            return 0.0, # Return 0 fitness if no features selected
        
        X_selected = X_train[:, mask]
        
        # Train a simple MLP
        clf = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=200, random_state=42)
        scores = cross_val_score(clf, X_selected, y_train, cv=3, scoring='accuracy')
        
        return scores.mean(),
    
    toolbox.register("evaluate", evalOneMax)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    population = toolbox.population(n=20)
    ngen = 10
    cxpb = 0.5
    mutpb = 0.2
    
    print("Starting Evolution...")
    final_pop = algorithms.eaSimple(population, toolbox, cxpb, mutpb, ngen, verbose=True)
    
    best_ind = tools.selBest(population, 1)[0]
    print(f"Best Individual: {best_ind}")
    print(f"Best Accuracy: {best_ind.fitness.values[0]}")
    
    selected_features_indices = [i for i, bit in enumerate(best_ind) if bit == 1]
    print(f"Selected Feature Indices: {selected_features_indices}")
    
    # Save selected feature mask
    np.save(os.path.join(processed_dir, 'selected_feature_mask.npy'), np.array(best_ind))
    print(f"Saved feature mask to {processed_dir}")

if __name__ == "__main__":
    run_ga_optimizer()
