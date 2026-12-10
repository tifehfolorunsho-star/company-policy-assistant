
import re
from pathlib import Path


# Find headings such as: ## 1. Entitlement
SECTION_PATTERN = re.compile(r"^##\s+(\d+)\.\s+(.+?)\s*$")


def load_policy_file(file_path):
    """
    Read one Markdown policy file and extract its numbered sections.
    """

    file_path = Path(file_path)

    content = file_path.read_text(encoding="utf-8-sig")
    lines = content.splitlines()

    doc_id = file_path.stem

    policy_title = file_path.stem
    for line in lines:
        if line.startswith("# "):
            policy_title = line[2:].strip()
            break

    sections = []
    current_section = None
    current_title = None
    current_lines = []

    for line in lines:
        match = SECTION_PATTERN.match(line)

        if match:
            # Save the previous section before starting another one.
            if current_section is not None:
                section_text = "\n".join(current_lines).strip()

                if section_text:
                    sections.append({
                        "doc_id": doc_id,
                        "policy_title": policy_title,
                        "section": current_section,
                        "section_title": current_title,
                        "text": section_text
                    })

            # Start the new section.
            current_section = match.group(1)
            current_title = match.group(2)
            current_lines = []

        elif current_section is not None:
            current_lines.append(line)

    # Save the final section in the document.
    if current_section is not None:
        section_text = "\n".join(current_lines).strip()

        if section_text:
            sections.append({
                "doc_id": doc_id,
                "policy_title": policy_title,
                "section": current_section,
                "section_title": current_title,
                "text": section_text
            })

    if not sections:
        raise ValueError(
            f"No numbered sections found in {file_path.name}"
        )

    return sections


def load_policy_documents(policy_dir="policies"):
    """
    Load all Markdown policy files from the policies folder.
    """

    project_root = Path(__file__).resolve().parent.parent
    policy_path = project_root / policy_dir

    if not policy_path.is_dir():
        raise FileNotFoundError(
            f"Policy folder not found: {policy_path}"
        )

    policy_files = sorted(policy_path.glob("*.md"))

    if not policy_files:
        raise FileNotFoundError(
            f"No Markdown policy files found in {policy_path}"
        )

    all_sections = []

    for file_path in policy_files:
        sections = load_policy_file(file_path)
        all_sections.extend(sections)

    return all_sections


if __name__ == "__main__":
    documents = load_policy_documents()

    print("Policy documents loaded successfully!")
    print("Total sections:", len(documents))

    print("\nFirst section preview:")

    first_section = documents[0]

    print("Document ID:", first_section["doc_id"])
    print("Policy title:", first_section["policy_title"])
    print("Section:", first_section["section"])
    print("Section title:", first_section["section_title"])
    print("Text:", first_section["text"])
