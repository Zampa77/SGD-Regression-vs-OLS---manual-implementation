# Main Imports
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler

# ====================================================================================
# OLS Closed Form VS Stochastic Gradient Descent Estimation - California Housing Dataset
# ====================================================================================


# ==========================================
# OLS Custom Function (Loss, Gradient. etc.)
# ==========================================
# Define Linear Regression (Solve Internally)
def lin_reg(X_og, y, rnd=3):
    # add bias term
    y = y.reshape(-1, 1)
    X = np.concatenate([np.ones((len(X_og), 1)), X_og], axis=1)
    coefs = np.linalg.inv(X.T @ X) @ (X.T @ y)
    inter, coefs = coefs[0].round(rnd), coefs[1:].round(rnd)
    return inter, coefs


# define predict function
def predict(X, W, b):
    return X @ W + b


# Define Loss (Sum of Squared Errors)
def loss(X, W, b, y):
    y_hat = predict(X, W, b)
    return np.sum((y - y_hat) ** 2)


# Define Gradient (for both W and b)
def grad(W, X, b, y):
    y_hat = X @ W + b
    error = y_hat - y
    n = len(y)
    W_upd = (2 / n) * X.T @ error
    b_upd = (2 / n) * np.sum(error)
    return b_upd, W_upd


# ========================================
# Loading the Data + Preprocessing
# ========================================
data = fetch_california_housing()

scl = StandardScaler()
X, y = data["data"], data["target"].reshape(-1, 1)
X = scl.fit_transform(X)

# ========================================
# Fit Closed Form OLS
# ========================================
cls_sol = lin_reg(X, y)


# ========================================
# SGD : Initialise HyperParameters
# ========================================
eta_g = 0.04
W_t = np.random.randn(X.shape[1], 1)
b = np.random.randn(1, 1)
losses = []
batch_size = 1000
n_epochs = 1200

# ========================================
# SGD : Training (mini-batch)
# ========================================
# implement minibatch
for epoch in range(n_epochs):
    mltpl = (1 / (epoch + 1)) ** (1 / 8)
    eta = eta_g * mltpl

    # mini batch
    epoch_idx = np.random.choice(range(len(X)), batch_size, replace=False)
    X_temp = X[epoch_idx]
    y_temp = y[epoch_idx]

    ll = loss(X_temp, W_t, b, y_temp)
    if (epoch + 1) % 100 == 0:
        print(f"Current Loss: {ll.round(2)}")

    losses.append(ll)
    b_upd, W_upd = grad(W_t, X_temp, b, y_temp)
    W_t -= eta * W_upd
    b -= eta * b_upd


# ========================================
# SGD : Plot Loss Convergence
# ========================================
plt.figure(figsize=(8, 5))
plt.plot(losses, color="#F36C0B", linewidth=2, label="Training Loss")
plt.title("Gradient Descent Convergence", fontsize=14, weight="bold")
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Loss (SSE)", fontsize=12)
plt.ylim(0, 2000)
plt.grid(alpha=0.3)
plt.legend(frameon=False)
plt.tight_layout()
plt.show()

# ========================================
# Compute SGD Metrics
# ========================================
preds = predict(X, W_t, b)
mae_g = np.mean(np.abs(y - preds)).round(2)
err_g = (mae_g / y.std()).round(2)
r2_g = (1 - np.sum(np.square(y - preds)) / np.sum(np.square(y - np.mean(y)))).round(2)

# ========================================
# Compute SGD Closed Form Metrics
# ========================================
preds = predict(X, cls_sol[1], cls_sol[0])
mae_c = np.mean(np.abs(y - preds)).round(2)
err_c = (mae_c / y.std()).round(2)
r2_c = (1 - np.sum(np.square(y - preds)) / np.sum(np.square(y - np.mean(y)))).round(2)


# ========================================
# Print Results
# ========================================
print("=" * 100)
print("🔹 Linear Regression vs Gradient Descent Comparison")
print("=" * 100)
print(f"{'Estimated W:':25} {np.round(W_t.ravel(), 2)}")
print(f"{'Closed Form Betas:':25} {np.round(cls_sol[1].ravel(), 2)}")
print("-" * 100)
print(f"{'Estimated b:':25} {b.item():.2f}")
print(f"{'Closed Form b:':25} {cls_sol[0].item():.2f}")
print("=" * 100)
print(f"{'Closed Form MAE:':25} {mae_c:.3f}")
print(f"{'Closed Form Err/Std:':25} {err_c:.3f}")
print(f"{'Closed Form R²:':25} {r2_c:.3f}")
print("-" * 100)
print(f"{'SGD MAE:':25} {mae_g:.3f}")
print(f"{'SGD Err/Std:':25} {err_g:.3f}")
print(f"{'SGD R²:':25} {r2_g:.3f}")
print("=" * 100)
