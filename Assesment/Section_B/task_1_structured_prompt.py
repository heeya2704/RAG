"""Section B - Task 1: Structured Prompt Builder for Food Delivery Chatbot."""

ALLOWED_ISSUE_TYPES = ("late delivery", "missing item", "wrong item")

SYSTEM_PROMPT = (
    "You are a food delivery customer support agent. "
    "Respond in a professional and helpful tone, acknowledge the customer's issue clearly, "
    "and keep every response under 80 words."
)

USER_MESSAGE_TEMPLATE = (
    "Customer Name: {customer_name}\n"
    "Order ID: {order_id}\n"
    "Issue Type: {issue_type}\n"
    "Please draft a helpful support reply addressing this ticket."
)


def validate_issue_type(issue_type: str) -> str:
    """Validate issue_type against allowed values; raise ValueError if invalid."""
    normalized = issue_type.strip().lower()
    if normalized not in ALLOWED_ISSUE_TYPES:
        allowed_str = ", ".join(f"'{item}'" for item in ALLOWED_ISSUE_TYPES)
        raise ValueError(
            f"Invalid issue_type '{issue_type}'. Allowed values are: {allowed_str}."
        )
    return normalized


def build_prompt_pair(customer_name: str, order_id: str, issue_type: str) -> tuple[str, str]:
    """Validate inputs and return (system_prompt, user_prompt)."""
    valid_issue = validate_issue_type(issue_type)
    user_prompt = USER_MESSAGE_TEMPLATE.format(
        customer_name=customer_name.strip(),
        order_id=order_id.strip(),
        issue_type=valid_issue,
    )
    return SYSTEM_PROMPT, user_prompt


def main() -> None:
    print("=== Section B - Task 1: Structured Prompt Builder ===\n")
    test_cases = [
        {"customer_name": "Aarav Mehta", "order_id": "FD-48219", "issue_type": "late delivery"},
        {"customer_name": "Priya Nair", "order_id": "FD-49004", "issue_type": "missing item"},
        {"customer_name": "Rohan Kapoor", "order_id": "FD-49512", "issue_type": "damaged box"},
    ]

    for idx, case in enumerate(test_cases, start=1):
        print(f"--- Test Case {idx} ---")
        try:
            sys_msg, usr_msg = build_prompt_pair(
                case["customer_name"], case["order_id"], case["issue_type"]
            )
            print(f"[SYSTEM PROMPT]\n{sys_msg}\n")
            print(f"[USER PROMPT]\n{usr_msg}\n")
        except ValueError as err:
            print(f"[VALIDATION ERROR] Unable to build prompt for {case['order_id']}: {err}\n")


if __name__ == "__main__":
    main()
