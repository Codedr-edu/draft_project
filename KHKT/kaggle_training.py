import os
import time
from kaggle.api.kaggle_api_extended import KaggleApi


def train_on_kaggle(api: KaggleApi, user_name: str, model_slug: str,
                    dataset_dir: str, notebook_dir: str,
                    use_gpu=True, timeout=7200):
    """
    Upload dataset + notebook lên Kaggle, trigger train, và chờ kết quả.
    - api: KaggleApi đã auth
    - user_name: username Kaggle
    - model_slug: slug định danh model (vd: "dog-cat-classifier")
    - dataset_dir: folder chứa dataset
    - notebook_dir: folder chứa train.ipynb + kernel-metadata.json
    - use_gpu: True để enable GPU
    - timeout: tối đa chờ (s)
    """

    # === 1. Upload Dataset ===
    dataset_slug = f"{user_name}/{model_slug}-dataset"
    try:
        api.dataset_create_new(
            folder=dataset_dir, convert_to_csv=False, dir_mode="tar")
        print(f"✅ Dataset created: {dataset_slug}")
    except Exception:
        api.dataset_create_version(
            folder=dataset_dir, version_notes="update", dir_mode="tar")
        print(f"🔄 Dataset updated: {dataset_slug}")

    # === 2. Push Notebook ===
    # kernel-metadata.json trong notebook_dir phải có "id": "username/model-slug-kernel"
    api.kernels_push(notebook_dir)
    print("✅ Notebook pushed to Kaggle")

    kernel_id = f"{user_name}/{model_slug}-kernel"

    # === 3. Polling until finish ===
    elapsed = 0
    while elapsed < timeout:
        status = api.kernel_status(kernel_id)
        print("⏳ Kernel status:", status)
        if status.get("status") == "complete":
            print("✅ Kernel finished")
            break
        elif status.get("status") == "error":
            raise RuntimeError("❌ Training failed on Kaggle")
        time.sleep(60)
        elapsed += 60
    else:
        raise TimeoutError("❌ Kernel did not finish in time")

    # === 4. Download Output ===
    output_dir = os.path.join("outputs", model_slug)
    os.makedirs(output_dir, exist_ok=True)
    api.kernel_output(kernel_id, path=output_dir)
    print("✅ Output downloaded to", output_dir)

    return output_dir
