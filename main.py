
from src.config import CONFIG


def main():
    """Initialize the CloudGuard AI application."""

    project_name = CONFIG["project"]["name"]
    project_version = CONFIG["project"]["version"]

    print("=" * 50)
    print(f"Welcome to {project_name}")
    print(f"Version: {project_version}")
    print("=" * 50)

    print("\nProject configuration loaded successfully.")

    print("\nConfigured dataset:")
    print(CONFIG["data"]["raw_path"])

    print("\nClassification target:")
    print(CONFIG["data"]["target_column"])

    print("\nConfigured risk classes:")
    for risk_class in CONFIG["classification"]["target_classes"]:
        print(f"- {risk_class}")


if __name__ == "__main__":
    main()
