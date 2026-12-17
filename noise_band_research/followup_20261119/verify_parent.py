"""Gate 0: reproduce the exact parent results before continuation analysis."""
import common


if __name__ == "__main__":
    result = common.verify_parent()
    common.save_json("parent_reproduction.json", result)
    print(result)
