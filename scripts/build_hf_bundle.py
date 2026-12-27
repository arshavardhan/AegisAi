import numpy as np
from sklearn.ensemble import RandomForestClassifier
from aegis import AegisModel

def main():
    np.random.seed(42)
    # 5 generic continuous features
    X_train = np.random.normal(loc=0.0, scale=1.0, size=(1000, 5))
    y_train = ((X_train[:, 0] * 1.5 + X_train[:, 1] * 0.8 - X_train[:, 2] * 1.2) > 0).astype(int)

    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_train, y_train)

    X_val = np.random.normal(loc=0.0, scale=1.0, size=(400, 5))
    y_val = ((X_val[:, 0] * 1.5 + X_val[:, 1] * 0.8 - X_val[:, 2] * 1.2) > 0).astype(int)

    shield = AegisModel(clf)
    shield.fit(X_train)
    shield.calibrate(X_val, y_val, method="isotonic")

    path = shield.save("hf_space/production_sample.aegis", metadata={"domain": "generic_multivariate", "features": 5})
    print(f"Successfully generated Aegis model bundle at: {path}")

if __name__ == "__main__":
    main()
