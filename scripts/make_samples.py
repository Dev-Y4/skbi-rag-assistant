"""Generate the sample corpus used by the demo and the tests.

Everything here is fictional, written for this assignment. No real company,
customer or personal data is used.

Deliberate properties of the corpus:
  * annual leave appears in exactly one document  -> Scenario 1
  * remote access duties are split across two     -> Scenario 2
  * maternity insurance appears nowhere           -> Scenario 3
  * the onboarding SOP exists in two versions     -> Scenario 4
  * one document is HR-restricted                 -> Scenario 5

Run:  python scripts/make_samples.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"

HR_POLICY = """NORTHWIND TECHNOLOGIES - EMPLOYEE HANDBOOK

1. Purpose
This handbook sets out the terms of employment for all permanent staff of Northwind
Technologies Private Limited. It is reviewed annually by the People Operations team.

2. Working Hours
Standard working hours are 09:30 to 18:30, Monday to Friday, with a one hour break.
Employees are expected to be reachable during core hours of 11:00 to 16:00.

3. Annual Leave Entitlement
All permanent employees are entitled to 24 days of paid annual leave per calendar year,
accrued at 2 days per completed month of service. Employees who have completed five
continuous years of service receive an additional 3 days, giving a total of 27 days.
A maximum of 10 unused days may be carried into the following calendar year. Any balance
above 10 days lapses on 31 December and is not encashable.

4. Sick Leave
Employees may take up to 12 days of paid sick leave per calendar year. A medical
certificate is required for any absence exceeding two consecutive working days.

5. Probation
New employees serve a probation period of six months. Annual leave accrues during
probation but may only be taken with the written approval of the reporting manager.

6. Notice Period
Confirmed employees must give 60 days written notice of resignation. During probation
the notice period is 15 days.
"""

IT_POLICY_PARAGRAPHS = [
    "NORTHWIND TECHNOLOGIES - IT ACCEPTABLE USE POLICY",
    "1. Scope",
    "This policy applies to all employees, contractors and third parties who access "
    "Northwind Technologies information systems, whether on company premises or remotely.",
    "2. Company Devices",
    "Company laptops remain the property of Northwind Technologies. Employees must not "
    "install unapproved software, disable endpoint protection, or grant another person "
    "access to a company device.",
    "3. Remote Access",
    "Employees working away from a company office must connect to internal systems "
    "through the corporate VPN at all times. Split tunnelling is not permitted. Public "
    "or shared Wi-Fi may only be used when the VPN is active. Employees must lock their "
    "screen whenever they step away from the device and must not work on company systems "
    "in a location where the screen is visible to the public.",
    "4. Software and Licensing",
    "All software must be requested through the IT service desk. Personal cloud storage "
    "accounts must not be used for company data.",
    "5. Reporting Faults",
    "Suspected device compromise, loss or theft must be reported to the IT service desk "
    "within one hour of discovery.",
]

INFOSEC_POLICY = """NORTHWIND TECHNOLOGIES - INFORMATION SECURITY POLICY

1. Objective
To protect the confidentiality, integrity and availability of Northwind Technologies
information assets and those entrusted to us by our clients.

2. Access Management
Access to systems is granted on the principle of least privilege. Access rights are
reviewed quarterly by the system owner and revoked within 24 hours of an employee
leaving the organisation.

3. Authentication
Multi-factor authentication is mandatory for all remote access to company systems,
including email, source control and the internal wiki. Passwords must be at least 14
characters and must not be reused across systems. Credentials must never be shared,
written down, or stored in plain text files.

4. Responsibilities When Working Remotely
Employees accessing company systems remotely are responsible for ensuring that the
network they use is trusted, that multi-factor authentication is enabled, and that no
company data is stored on personal devices or personal cloud accounts. Confidential
documents must not be printed outside a company office. Any suspected security incident
must be reported to the Information Security team immediately and no later than one hour
after discovery.

5. Data Classification
Information is classified as Public, Internal, Confidential or Restricted. Restricted
information may only be accessed by named individuals listed in the system of record.

6. Incident Response
The Information Security team maintains a 24x7 incident response rota. All incidents are
logged, triaged within one hour, and reviewed at the monthly security forum.
"""

SOP_V1 = """STANDARD OPERATING PROCEDURE - EMPLOYEE ONBOARDING
Document reference: SOP-HR-014
Version: 1.0
Effective date: 12 January 2024

1. Purpose
To define the steps required to onboard a new employee from offer acceptance to the end
of the first week.

2. Pre-Joining Checks
The People Operations team collects proof of identity, educational certificates and two
professional references. Background verification is carried out by an external vendor
and must be completed before the joining date.

3. Equipment Provisioning
IT provisions a laptop and issues credentials two working days before the joining date.
The default allocation is an 8 GB laptop.

4. First Day
The new employee attends an induction session covering company structure, the employee
handbook and the IT acceptable use policy. The reporting manager assigns a buddy.

5. First Week
The employee completes mandatory information security training. The reporting manager
sets objectives for the probation period.

6. Review
Onboarding completion is recorded in the HR system within 10 working days of joining.
"""

SOP_V2 = """STANDARD OPERATING PROCEDURE - EMPLOYEE ONBOARDING
Document reference: SOP-HR-014
Version: 2.0
Effective date: 03 March 2026

1. Purpose
To define the steps required to onboard a new employee from offer acceptance to the end
of the first month.

2. Pre-Joining Checks
The People Operations team collects proof of identity, educational certificates and two
professional references. Background verification is carried out by an external vendor and
must be completed before the joining date. From version 2.0, a digital right-to-work
check is also mandatory and is stored against the employee record.

3. Equipment Provisioning
IT provisions a laptop and issues credentials five working days before the joining date.
The default allocation is a 16 GB laptop. Hardware requests above the default require
approval from the department head.

4. First Day
The new employee attends an induction session covering company structure, the employee
handbook, the IT acceptable use policy and the information security policy. The reporting
manager assigns a buddy and a technical mentor.

5. First Week
The employee completes mandatory information security training and data protection
training. The reporting manager sets objectives for the probation period.

6. First Month
A structured 30 day check-in is held between the employee, the reporting manager and a
People Operations representative. This step did not exist in version 1.0.

7. Review
Onboarding completion is recorded in the HR system within 5 working days of joining.
"""

EXEC_COMP = """NORTHWIND TECHNOLOGIES - EXECUTIVE COMPENSATION POLICY
CLASSIFICATION: RESTRICTED - HR ADMINISTRATORS ONLY

1. Scope
This policy covers compensation for employees at Vice President grade and above. It is
not published in the employee handbook and must not be disclosed to staff below HR
administrator level.

2. Annual Bonus Ceiling
The executive annual bonus is capped at 40 percent of fixed annual compensation. Payment
is conditional on the company achieving at least 85 percent of its revenue target for the
financial year.

3. Long Term Incentive
Executives are eligible for a long term incentive award of up to 2,500 restricted stock
units, vesting over four years with a one year cliff.

4. Severance
Executives separated without cause receive six months of fixed compensation in addition
to statutory dues.
"""


def write_pdf(path: Path, text: str) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story = []

    # Emit headings as their own paragraphs. If a heading is glued to the body
    # text that follows it, pdfplumber extracts both on one line and the
    # chunker cannot see the section boundary -- which costs citation
    # granularity on exactly the document the demo leans on.
    def is_heading(line: str) -> bool:
        stripped = line.strip()
        if not stripped or len(stripped) > 70:
            return False
        return bool(re.match(r"^\d+(\.\d+)*\.?\s+[A-Z]", stripped)) or (
            stripped.isupper() and len(stripped.split()) > 1
        )

    buffer: List[str] = []

    def flush() -> None:
        if buffer:
            body = " ".join(x.strip() for x in buffer if x.strip())
            if body:
                story.append(Paragraph(body, styles["BodyText"]))
                story.append(Spacer(1, 3 * mm))
            buffer.clear()

    for raw_line in text.strip().splitlines():
        if is_heading(raw_line):
            flush()
            story.append(Paragraph(raw_line.strip(), styles["Heading2"]))
            story.append(Spacer(1, 2 * mm))
        elif not raw_line.strip():
            flush()
        else:
            buffer.append(raw_line)
    flush()

    SimpleDocTemplate(str(path), pagesize=A4, title=path.stem).build(story)


def write_docx(path: Path, paragraphs) -> None:
    import docx

    document = docx.Document()
    for para in paragraphs:
        is_heading = len(para) < 80 and para.rstrip().endswith(tuple("0123456789")) is False and (
            para.isupper() or para[:2].strip().rstrip(".").isdigit()
        )
        document.add_heading(para, level=1) if is_heading else document.add_paragraph(para)
    document.save(str(path))


def main() -> int:
    SAMPLES.mkdir(parents=True, exist_ok=True)

    (SAMPLES / "Information_Security_Policy.txt").write_text(INFOSEC_POLICY, encoding="utf-8")
    (SAMPLES / "SOP_Employee_Onboarding_v1.txt").write_text(SOP_V1, encoding="utf-8")
    (SAMPLES / "SOP_Employee_Onboarding_v2.txt").write_text(SOP_V2, encoding="utf-8")
    (SAMPLES / "Executive_Compensation_Policy.txt").write_text(EXEC_COMP, encoding="utf-8")

    try:
        write_pdf(SAMPLES / "HR_Policy_Handbook.pdf", HR_POLICY)
    except Exception as exc:
        print("PDF generation failed ({0}); writing .txt instead".format(exc))
        (SAMPLES / "HR_Policy_Handbook.txt").write_text(HR_POLICY, encoding="utf-8")

    try:
        write_docx(SAMPLES / "IT_Acceptable_Use_Policy.docx", IT_POLICY_PARAGRAPHS)
    except Exception as exc:
        print("DOCX generation failed ({0}); writing .txt instead".format(exc))
        (SAMPLES / "IT_Acceptable_Use_Policy.txt").write_text(
            "\n\n".join(IT_POLICY_PARAGRAPHS), encoding="utf-8"
        )

    for item in sorted(SAMPLES.iterdir()):
        print("  {0:45s} {1:6d} bytes".format(item.name, item.stat().st_size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
