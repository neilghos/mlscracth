import torch
import matplotlib.pyplot as plt

def main():
    # 1. Create raw data x (a straight line from -5 to 5)
    # We use linspace to generate 100 evenly spaced points
    x = torch.linspace(-5, 5, 100)

    # 2. Create the higher-order features (Polynomials)
    x1 = x          # Degree 1: Straight line
    x2 = x ** 2     # Degree 2: U-Shape (Parabola)
    x3 = x ** 3     # Degree 3: S-Shape (Cubic)

    # 3. Assign manual weights (The "Volume Knobs")
    # Try changing these numbers and re-running the script to see how the final line bends!
    w1 = 1.0   # Weight for the straight line
    w2 = -0.5  # Weight for the U-shape (a negative weight flips the U upside down!)
    w3 = 0.1   # Weight for the S-shape
    b = 2.0    # Bias (shifts the whole final line up by 2 on the y-axis)

    # 4. Mix them together!
    y_mixed = (w1 * x1) + (w2 * x2) + (w3 * x3) + b

    # Generate some noisy data points to see how the features fit them
    x_data = torch.linspace(-5, 5, 30)
    noise = torch.randn(30) * 5.0
    y_data = (w1 * x_data) + (w2 * x_data**2) + (w3 * x_data**3) + b + noise
    
    # Generate a Test Set (new random x values, new noise)
    x_test = torch.empty(20).uniform_(-5, 5)
    test_noise = torch.randn(20) * 5.0
    y_test = (w1 * x_test) + (w2 * x_test**2) + (w3 * x_test**3) + b + test_noise

    # 5. Plot everything on a 2x2 grid
    plt.figure(figsize=(12, 8))

    # Top-Left: Degree 1
    plt.subplot(2, 2, 1)
    plt.plot(x, w1 * x1 + b, color='blue', linewidth=2, label='w1*x + b')
    plt.scatter(x_data, y_data, color='black', alpha=0.5, label='Data Points')
    plt.title(f"Feature 1 (x^1)\nWeight: {w1}")
    plt.xlabel('Original x scale (-5 to 5)')
    plt.legend()
    plt.grid(True)

    # Top-Right: Degree 2
    plt.subplot(2, 2, 2)
    # Sort x2 so the theoretical line plots cleanly left-to-right
    sorted_x2, _ = torch.sort(x2)
    plt.plot(sorted_x2, w2 * sorted_x2 + b, color='orange', linewidth=2, label='w2*x^2 + b')
    plt.scatter(x_data**2, y_data, color='black', alpha=0.5, label='Data Points in x^2 space')
    plt.title(f"Feature 2 (x^2) - U-Shape\nWeight: {w2}")
    plt.xlabel('x^2 feature scale (0 to 25)')
    plt.legend()
    plt.grid(True)

    # Bottom-Left: Degree 3
    plt.subplot(2, 2, 3)
    plt.plot(x3, w3 * x3 + b, color='green', linewidth=2, label='w3*x^3 + b')
    plt.scatter(x_data**3, y_data, color='black', alpha=0.5, label='Data Points in x^3 space')
    plt.title(f"Feature 3 (x^3) - S-Shape\nWeight: {w3}")
    plt.xlabel('x^3 feature scale (-125 to 125)')
    plt.legend()
    plt.grid(True)

    # Bottom-Right: The Final Mixed Result
    plt.subplot(2, 2, 4)
    plt.plot(x, y_mixed, color='red', linewidth=3, label='True Pattern (100 points)')
    plt.scatter(x_data, y_data, color='black', label='Training Data (30 points)')
    plt.scatter(x_test, y_test, color='blue', marker='^', s=60, label='Test Data (20 points)')
    plt.title(f"Final Mixed Line\ny = ({w1}*x) + ({w2}*x^2) + ({w3}*x^3) + {b}")
    plt.xlabel('Original x scale (-5 to 5)')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
