"""Consent screen. THE TEXT BELOW IS A PLACEHOLDER, not approved consent wording."""
import hashlib
from pathlib import Path

PLACEHOLDER = """\
********************************************************************************
*  PLACEHOLDER CONSENT TEXT - NOT APPROVED - DO NOT USE WITH PARTICIPANTS      *
*  Replace with IRB-APPROVED WORDING via --consent-file before data collection *
********************************************************************************
[IRB-APPROVED STUDY TITLE, INVESTIGATOR AND CONTACT DETAILS GO HERE]
[IRB-APPROVED PURPOSE, PROCEDURES, DURATION, RISKS AND BENEFITS GO HERE]
[IRB-APPROVED STATEMENT ON VOLUNTARY PARTICIPATION AND WITHDRAWAL GOES HERE]
[IRB-APPROVED STATEMENT ON WHAT IS LOGGED, STORAGE AND RETENTION GOES HERE]
"""
AGREE = "I AGREE"


def ask(path=None, read=input, show=print) -> dict | None:
    """Show the text; return a consent record, or None if declined. No name or signature is stored."""
    text = Path(path).read_text() if path else PLACEHOLDER
    show(text)
    try:
        answer = read(f'Type "{AGREE}" to take part, or anything else to stop: ')
    except EOFError:
        return None
    if answer.strip().upper() != AGREE:
        return None
    return {"agreed": True, "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "placeholder_text": path is None}
