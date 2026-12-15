"""Simulated role-based access control.

The assignment requires that filtering happen *before or during retrieval*,
not in the final prompt. We therefore attach an ACL to every chunk at ingest
time and filter the candidate set inside the vector store, so restricted text
is never embedded into a prompt, never logged as context, and never reaches
the LLM. A prompt-level instruction would be a request; this is enforcement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set

# Role hierarchy. A role implicitly holds every clearance it inherits.
ROLE_INHERITANCE: Dict[str, List[str]] = {
    "employee": ["public", "employee"],
    "it_admin": ["public", "employee", "it_restricted"],
    "hr_admin": ["public", "employee", "hr_restricted"],
}


@dataclass(frozen=True)
class User:
    username: str
    display_name: str
    role: str

    @property
    def clearances(self) -> Set[str]:
        """Every ACL tag this user may read."""
        return set(ROLE_INHERITANCE.get(self.role, ["public"]))


# Demo directory. In production this would come from an IdP / SSO claim.
USERS: Dict[str, User] = {
    "alice": User("alice", "Alice Pereira (Employee)", "employee"),
    "bob": User("bob", "Bob Mehta (HR Admin)", "hr_admin"),
    "carol": User("carol", "Carol Nair (IT Admin)", "it_admin"),
}

# Default ACL applied to anything uploaded without an explicit choice.
DEFAULT_ACL = "employee"

# ACL tags offered in the UI, with human labels.
ACL_CHOICES: Dict[str, str] = {
    "public": "Public - anyone",
    "employee": "Employee - all staff",
    "hr_restricted": "HR Restricted - HR admins only",
    "it_restricted": "IT Restricted - IT admins only",
}


def get_user(username: str) -> User:
    if username not in USERS:
        raise KeyError("Unknown user: {0}".format(username))
    return USERS[username]


def can_read(user: User, acl: str) -> bool:
    """True if ``user`` is cleared for a chunk tagged ``acl``."""
    return acl in user.clearances
