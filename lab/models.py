"""Research records and evidence gates."""
from dataclasses import asdict, dataclass
from datetime import date
from urllib.parse import urlparse

@dataclass(frozen=True)
class Paper:
    id: str
    title: str
    authors: str
    year: int
    venue: str
    status: str
    url: str
    domain: str
    contribution: str
    limitation: str
    verified_on: str

    def validate(self) -> None:
        if not self.id or not self.title or not self.authors:
            raise ValueError("missing bibliographic identity")
        if self.status not in {"Peer-reviewed", "Book chapter", "Preprint", "Technical report", "Publisher correction", "Unverified metadata"}:
            raise ValueError("invalid publication status")
        if urlparse(self.url).scheme != "https":
            raise ValueError("sources must use HTTPS")
        if not 1900 <= self.year <= date.today().year + 1:
            raise ValueError("invalid year")
        date.fromisoformat(self.verified_on)

    def to_dict(self) -> dict:
        self.validate()
        return asdict(self)

@dataclass(frozen=True)
class Claim:
    id: str
    statement: str
    status: str
    evidence: tuple[str, ...]
    limitations: str
    independent_review: bool = False
    formal_certificate: str = ""
    external_review: str = ""

    def validate(self) -> None:
        if self.status not in {"Speculative", "Hypothesis", "Preliminary", "Experimentally supported", "Replicated", "Formally verified", "Peer-reviewed"}:
            raise ValueError("unrecognized evidence status")
        if not self.statement or not self.limitations:
            raise ValueError("claim needs statement and limitations")
        if self.status not in {"Speculative", "Hypothesis"} and not self.evidence:
            raise ValueError("evidence required")
        if self.status == "Replicated" and not self.independent_review:
            raise ValueError("independent replication required")
        if self.status == "Formally verified" and not self.formal_certificate:
            raise ValueError("formal certificate required")
        if self.status == "Peer-reviewed" and not self.external_review:
            raise ValueError("external review record required")
