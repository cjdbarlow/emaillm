#!/usr/bin/env python3

# Process .mbox files and produce a JSON representation of the content

import mailbox
import json
from email.utils import parseaddr, getaddresses, parsedate_to_datetime
from email.header import decode_header
from pathlib import Path


# Function to decode email header values
def decode_header_value(value):
    if value is None:
        return ""

    decoded_parts = []
    for part, encoding in decode_header(value):
        if isinstance(part, bytes):
            decoded_parts.append(part.decode(encoding or 'utf-8', errors='replace'))
        else:
            decoded_parts.append(part)
    return ''.join(decoded_parts)


# Extract plain text from body of email message
def get_plain_text_body(message):
    if message.is_multipart():
        for part in message.walk():
            content_type = part.get_content_type()
            content_disposition = str(part.get("Content-Disposition", ""))

            # Skip attachments
            if "attachment" in content_disposition:
                continue

            if content_type == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or 'utf-8'
                    return payload.decode(charset, errors='replace')
    else:
        content_type = message.get_content_type()
        if content_type == "text/plain":
            payload = message.get_payload(decode=True)
            if payload:
                charset = message.get_content_charset() or 'utf-8'
                return payload.decode(charset, errors='replace')

    return ""


def get_attachment_names(message):
    """Extract attachment filenames from email message."""
    attachments = []

    if message.is_multipart():
        for part in message.walk():
            content_disposition = str(part.get("Content-Disposition", ""))

            if "attachment" in content_disposition:
                filename = part.get_filename()
                if filename:
                    attachments.append(decode_header_value(filename))

    return attachments


# Parse email message and return a structure output
def parse_email(message):
    # Get sender
    sender_raw = message.get("From", "")
    sender_email = parseaddr(decode_header_value(sender_raw))[1]

    # Get recipients (To field) - may be multiple
    recipient_raw = message.get("To", "")
    recipients = [email for name, email in getaddresses([decode_header_value(recipient_raw)])]

    # Get subject
    subject = decode_header_value(message.get("Subject", ""))

    # Get date
    date_str = message.get("Date", "")
    try:
        date_parsed = parsedate_to_datetime(date_str)
        date_iso = date_parsed.isoformat()
    except (ValueError, TypeError):
        date_iso = date_str  # Fall back to raw string if parsing fails

    # Get body
    body = get_plain_text_body(message)

    # Get attachments
    attachments = get_attachment_names(message)

    return {
        "sender_email": sender_email,
        "recipient_emails": recipients,
        "subject": subject,
        "date": date_iso,
        "body": body,
        "attachments": attachments
    }

def main():
    # Find the mbox's in resources
    resources_dir = Path(__file__).parent / "resources"
    mbox_dirs = list(resources_dir.glob("*.mbox"))

    if not mbox_dirs:
        print("No .mbox found in resources/")
        return


    # Process each email, in each mbox
    all_emails = []

    for mbox_dir in mbox_dirs:                                                                             
        print(f"Processing {mbox_dir.name}...")                                                            
                                                                                                            
        mbox_file = mbox_dir / "mbox"                                                                      
        if not mbox_file.exists():                                                                         
            print(f"Warning: No mbox file found in {mbox_dir}")                                            
            continue                                                                                       
                                                                                                            
        mbox = mailbox.mbox(str(mbox_file))                                                                
        for i, message in enumerate(mbox):                                                                 
            try:                                                                                           
                all_emails.append(parse_email(message))                                                    
            except Exception as e:                                                                         
                print(f"Error parsing email {i}: {e}")

    print(f"\nTotal emails: {len(all_emails)}")

    # Write to JSON
    output_file = Path(__file__).parent / "resources/emails.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_emails, f, ensure_ascii=False, indent=2)

    print(f"Output written to {output_file}")


if __name__ == "__main__":
    main()
