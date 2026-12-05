import os
import torch
import joblib

ROOT = r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"

MODEL_EXTENSIONS = {".pth", ".pt", ".pkl", ".joblib"}

print("=" * 90)
print("DLBEA FUSION MODEL INSPECTION")
print("=" * 90)

files = []

for root, dirs, filenames in os.walk(os.path.join(ROOT, "models")):
    for filename in filenames:
        ext = os.path.splitext(filename)[1].lower()
        if ext in MODEL_EXTENSIONS:
            files.append(os.path.join(root, filename))

print(f"\nModel files found: {len(files)}")

for path in sorted(files):

    rel = os.path.relpath(path, ROOT)

    print("\n" + "-" * 90)
    print("FILE:", rel)

    try:
        ext = os.path.splitext(path)[1].lower()

        # ---------------------------------------------------------
        # PyTorch
        # ---------------------------------------------------------
        if ext in {".pth", ".pt"}:

            obj = torch.load(
                path,
                map_location="cpu",
                weights_only=False
            )

            print("TYPE: PyTorch")

            if isinstance(obj, dict):

                print("OBJECT: state/checkpoint dictionary")
                print("KEYS:", list(obj.keys())[:30])

                for key, value in obj.items():

                    if torch.is_tensor(value):
                        print(
                            f"  tensor: {key:30s} "
                            f"shape={tuple(value.shape)}"
                        )

                    elif isinstance(value, dict):
                        print(
                            f"  dict:   {key:30s} "
                            f"keys={list(value.keys())[:10]}"
                        )

                    elif isinstance(value, list):
                        print(
                            f"  list:   {key:30s} "
                            f"length={len(value)}"
                        )

                    else:
                        print(
                            f"  {type(value).__name__:8s}: "
                            f"{key}"
                        )

            else:
                print("OBJECT TYPE:", type(obj))

                if hasattr(obj, "state_dict"):
                    print("HAS STATE_DICT: YES")

                if hasattr(obj, "classes_"):
                    print("CLASSES:", obj.classes_)

                if hasattr(obj, "n_features_in_"):
                    print("N FEATURES:", obj.n_features_in_)

        # ---------------------------------------------------------
        # Joblib / Pickle
        # ---------------------------------------------------------
        elif ext in {".pkl", ".joblib"}:

            obj = joblib.load(path)

            print("TYPE: Joblib/Pickle")
            print("OBJECT:", type(obj))

            if hasattr(obj, "classes_"):
                print("CLASSES:", obj.classes_)

            if hasattr(obj, "n_features_in_"):
                print("N FEATURES:", obj.n_features_in_)

            if hasattr(obj, "coef_"):
                try:
                    print("COEF SHAPE:", obj.coef_.shape)
                except:
                    pass

            if hasattr(obj, "support_vectors_"):
                try:
                    print(
                        "SUPPORT VECTOR SHAPE:",
                        obj.support_vectors_.shape
                    )
                except:
                    pass

    except Exception as e:

        print("STATUS: COULD NOT INSPECT")
        print("ERROR:", type(e).__name__, str(e))

print("\n" + "=" * 90)
print("INSPECTION COMPLETE")
print("=" * 90)