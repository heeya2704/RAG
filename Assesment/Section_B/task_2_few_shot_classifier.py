"""Section B - Task 2: Few-Shot Complaint Classifier Prompt Builder."""

CATEGORIES = ("Late Delivery", "Wrong Item", "Missing Item", "Poor Quality")

examples: list[dict[str, str]] = [
    {
        "input": "My biryani arrived 55 minutes after the promised time and the rider was still blocks away.",
        "output": "Late Delivery",
    },
    {
        "input": "I ordered a paneer tikka wrap, but the bag contained a chicken burger instead.",
        "output": "Wrong Item",
    },
    {
        "input": "The main curry bowl and two naans are there, yet the mango lassi I paid for is not in the bag.",
        "output": "Missing Item",
    },
    {
        "input": "The fries were completely soggy and the pizza tasted stale and burnt around the crust.",
        "output": "Poor Quality",
    },
]


def add_example(text: str, label: str) -> None:
    """Append a new labelled example pair to the global few-shot examples list."""
    if label not in CATEGORIES:
        raise ValueError(f"Unsupported label '{label}'. Choose from: {CATEGORIES}")
    examples.append({"input": text.strip(), "output": label})


def build_few_shot_prompt(complaint_text: str) -> str:
    """Build a structured few-shot classification prompt ready for an LLM API."""
    categories_str = ", ".join(f"'{cat}'" for cat in CATEGORIES)
    lines = [
        f"Classify each food delivery customer complaint into exactly one category: {categories_str}.",
        "",
    ]
    for ex in examples:
        lines.append(f"Input: {ex['input']}")
        lines.append(f"Output: {ex['output']}")
        lines.append("")

    lines.append(f"Input: {complaint_text.strip()}")
    lines.append("Output:")
    return "\n".join(lines)


def main() -> None:
    print("=== Section B - Task 2: Few-Shot Complaint Classifier Prompt Builder ===\n")

    complaint_1 = "The soup spilled everywhere inside the bag and the noodles were cold and clumped together."
    print("--- Prompt 1 (Initial 4 Examples) ---")
    print(build_few_shot_prompt(complaint_1))
    print()

    # Add a 5th labelled example dynamically
    new_text = "I requested garlic bread with extra cheese, but they sent plain salted breadsticks."
    new_label = "Wrong Item"
    add_example(new_text, new_label)

    complaint_2 = "My lunch order still hasn't reached me even after an hour past the estimated arrival window."
    prompt_2 = build_few_shot_prompt(complaint_2)
    print("--- Prompt 2 (After add_example, Now 5 Examples) ---")
    print(prompt_2)
    print(f"\nVerified new example present in Prompt 2: {new_text in prompt_2}")


if __name__ == "__main__":
    main()
