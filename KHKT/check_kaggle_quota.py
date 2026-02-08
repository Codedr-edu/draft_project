from kaggle.api.kaggle_api_extended import KaggleApi


def check_kaggle_quota(api: KaggleApi, device: str = "gpu"):
    """
    Kiểm tra quota Kaggle GPU/CPU.
    device: "gpu" hoặc "cpu"
    return: (ok: bool, remaining: float, used: float, limit: float)
    """
    try:
        profile = api.get_user_profile(api.get_config_value("username"))
        resources = profile.get("resources", {})

        if device not in resources:
            return False, 0, 0, 0

        used = resources[device].get("hoursUsed", 0)
        limit = resources[device].get("hourlyQuota", 0)
        remaining = max(limit - used, 0)

        return remaining > 0, remaining, used, limit

    except Exception as e:
        print("⚠️ Lỗi khi check quota:", e)
        return False, 0, 0, 0
