from typing import Tuple

def print_confidence_interval(label: str, ci: Tuple[float, float]) -> None:
    """Print confidence interval in a clean format."""
    print(f"{label}: ({ci[0]:.3f}, {ci[1]:.3f})")