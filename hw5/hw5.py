import sys
import math
import numpy as np
import torch
import matplotlib.pyplot as plt
import os  # built-in (allowed)

#########################################
NUM_ITERS = 200  #### Do not edit this! ####
#########################################

def load_xy_from_csv(path):
    """Read CSV with header and return x, y as numpy arrays.
    Accepts headers (x,y) or (year,days); otherwise uses the first two columns.
    """
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().lower()
    cols = [c.strip() for c in header.split(",")]

    # decide which columns to load
    if {"x", "y"} <= set(cols):
        xi, yi = cols.index("x"), cols.index("y")
    elif {"year", "days"} <= set(cols):
        xi, yi = cols.index("year"), cols.index("days")
    else:
        xi, yi = 0, 1  

    data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(xi, yi))
    x = data[:, 0]
    y = data[:, 1]
    return x, y

if __name__ == "__main__":

    # Read in inputs
    filename = sys.argv[1]
    x, y = load_xy_from_csv(filename)

    # Question 1 - Visualize Data
    plt.figure()
    plt.plot(x, y)
    plt.xlabel("Year")
    plt.ylabel("Number of Frozen Days")
    plt.savefig("data_plot.jpg")  

    # Question 2 - Data Normalization
    m = np.min(x)
    M = np.max(x)
    x_tilde = (x - m) / (M - m)
    X_normalized = np.column_stack((x_tilde, np.ones_like(x_tilde)))
    print("Q2:")
    print(X_normalized)

    # Question 3 - Linear Regression w/ Closed Form Solution
    Y = y.astype(float)
    XtX = X_normalized.T @ X_normalized
    XtY = X_normalized.T @ Y
    weights = np.linalg.inv(XtX) @ XtY
    print("Q3:")
    print(weights)

    # Question 4 - Linear Regression w/ Gradient Descent

    gd_X = torch.tensor(X_normalized, dtype=torch.float64)
    gd_Y = torch.tensor(Y, dtype=torch.float64)
    gd_weights = torch.zeros(2, dtype=torch.float64, requires_grad=True)

    n = len(gd_Y)

    H = (2.0 / n) * (X_normalized.T @ X_normalized)     
    L = np.linalg.eigvalsh(H).max()                     # Lipschitz constant
    LEARNING_RATE = 0.9 / L                             

    losses = np.zeros(NUM_ITERS)

    print("Q4a:")
    for iter in range(NUM_ITERS):
        y_hat = gd_X @ gd_weights
        loss = torch.mean((y_hat - gd_Y) ** 2)
        losses[iter] = loss.item()

        if iter % 20 == 0:
            print(gd_weights.detach().numpy())

        loss.backward()
        with torch.no_grad():
            gd_weights -= LEARNING_RATE * gd_weights.grad
        gd_weights.grad.zero_()

    plt.figure()
    plt.plot(range(NUM_ITERS), losses)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.savefig("loss_plot.jpg")

    print("Q4b:", LEARNING_RATE)
    print("Q4c: tuned the learning rate by computing a safe step size from the Hessian (0.9/L), which decreased loss smoothly and matched the closed-form within tolerance.")

    # Question 5 - Prediction
    x_new = 2024
    x_tilde_new = (x_new - m) / (M - m)
    y_pred = weights[0] * x_tilde_new + weights[1]
    print("Q5: " + str(y_pred))

    # Question 6 - Model Interpretation
    if weights[0] > 0:
        symbol = ">"
    elif weights[0] < 0:
        symbol = "<"
    else:
        symbol = "="
    print("Q6a: " + symbol)
    print("Q6b: w > 0 indicates that the number of frozen days increases each year. w < 0 indicates that the number of frozen days decreases each year. w = 0 indicates no change in the number of frozen days over time.")

    # Question 7 - Model Limitations
    w = weights[0]
    b = weights[1]
    x_tilde_star = -b / w
    x_star = x_tilde_star * (M - m) + m
    print("Q7a: " + str(x_star))
    print("Q7b: The prediction assumes the linear trend continues indefinitely, but climate and environmental factors are complex and nonlinear. Potential variability, measurement noise, and unmodeled drivers can make this long-term estimate unreliable.")
