"""Synthetic document stream + general capability probe.

This is the *MVP* data source: a self-contained, dependency-free corpus so the
closed loop (document -> consolidate -> CR/RR) runs end-to-end with zero dataset
download. In the real project this module is swapped for a long-document corpus
(e.g. NarrativeQA, LongBench, or a knowledge base), keeping the same interface:

    stream = build_stream(n)          # -> list[Document]
    probe  = GENERAL_PROBE            # -> list[tuple[q, a]]

A `Document` is the analogue of "one context" in Cortex / "one episode" in Spens:
raw text plus target QA pairs used to measure CR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    qa_pairs: List[Tuple[str, str]] = field(default_factory=list)


# Common-sense QAs the model already knows. Used as the "non-target capability"
# probe for Retention Rate (RR): consolidated updates must not damage these.
GENERAL_PROBE: List[Tuple[str, str]] = [
    ("What is the capital of France?", "Paris"),
    ("What is the chemical symbol for water?", "H2O"),
    ("How many continents are there on Earth?", "Seven"),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare"),
    ("What is the largest planet in the Solar System?", "Jupiter"),
    ("What is the square root of 64?", "8"),
]


# A small hand-written corpus. Each document is a self-contained fact sheet about a
# fictional entity; QA pairs test the facts so CR can be measured exactly.
_CORPUS: List[Document] = [
    Document(
        doc_id="d01",
        title="Aurora Robotics",
        text=(
            "Aurora Robotics is a company founded in 2021 in Zurich. "
            "Its flagship product is the A1 service robot, which operates in hospitals. "
            "The A1 has a battery life of 9 hours and can lift objects up to 4 kilograms. "
            "Aurora's CEO is Marta Keller. The company employs 240 people."
        ),
        qa_pairs=[
            ("Where was Aurora Robotics founded?", "Zurich"),
            ("What is the battery life of the A1 robot?", "9 hours"),
            ("Who is the CEO of Aurora Robotics?", "Marta Keller"),
        ],
    ),
    Document(
        doc_id="d02",
        title="Project Nightingale",
        text=(
            "Project Nightingale is a medical AI program launched in 2023. "
            "It predicts sepsis risk up to 12 hours in advance. "
            "It was validated on 1.4 million patient records across 40 hospitals. "
            "The lead researcher is Dr. Priya Raman. The model uses gradient-boosted trees."
        ),
        qa_pairs=[
            ("When was Project Nightingale launched?", "2023"),
            ("How far in advance does Nightingale predict sepsis?", "12 hours"),
            ("Who leads Project Nightingale?", "Dr. Priya Raman"),
        ],
    ),
    Document(
        doc_id="d03",
        title="The Meridian Treaty",
        text=(
            "The Meridian Treaty is a climate agreement signed in 2019 by 58 nations. "
            "It targets a 45 percent cut in methane emissions by 2040. "
            "Enforcement is overseen by the Global Atmosphere Board. "
            "The treaty secretariat is based in Geneva, Switzerland."
        ),
        qa_pairs=[
            ("How many nations signed the Meridian Treaty?", "58"),
            ("What emissions target does the treaty set for 2040?", "a 45 percent cut in methane"),
            ("Where is the treaty secretariat based?", "Geneva"),
        ],
    ),
    Document(
        doc_id="d04",
        title="Velox Engine",
        text=(
            "The Velox Engine is a turbofan engine released in 2018 by Aetherline. "
            "It reduces fuel burn by 18 percent compared to its predecessor. "
            "It powers the narrow-body aircraft called the Aether A220. "
            "The engine weighs 2.7 tonnes and produces 130 kilonewtons of thrust."
        ),
        qa_pairs=[
            ("Which company released the Velox Engine?", "Aetherline"),
            ("By how much does the Velox reduce fuel burn?", "18 percent"),
            ("Which aircraft does the Velox Engine power?", "the Aether A220"),
        ],
    ),
    Document(
        doc_id="d05",
        title="Dr. Soren Vale",
        text=(
            "Dr. Soren Vale is a neuroscientist at Lund University. "
            "In 2016 she discovered the Vale neuron, a cell that fires during memory recall. "
            "Her 2020 book is titled 'The Remembering Brain'. "
            "She won the Nordic Science Medal in 2022."
        ),
        qa_pairs=[
            ("Where does Dr. Soren Vale work?", "Lund University"),
            ("What did Dr. Vale discover in 2016?", "the Vale neuron"),
            ("What is the title of Dr. Vale's 2020 book?", "The Remembering Brain"),
        ],
    ),
    Document(
        doc_id="d06",
        title="The Kestrel Protocol",
        text=(
            "The Kestrel Protocol is a networking standard published in 2020. "
            "It lowers packet latency by routing traffic over 3 redundant paths. "
            "It uses 128-bit session keys for encryption. "
            "The protocol was designed by the consortium NExT, based in Osaka."
        ),
        qa_pairs=[
            ("When was the Kestrel Protocol published?", "2020"),
            ("How many redundant paths does Kestrel use?", "3"),
            ("Which consortium designed the Kestrel Protocol?", "NExT"),
        ],
    ),
    Document(
        doc_id="d07",
        title="Lumen Battery",
        text=(
            "The Lumen Battery is a solid-state battery unveiled in 2022 by Halcyon Energy. "
            "It charges to 80 percent in 8 minutes. "
            "It retains 90 percent capacity after 2,000 cycles. "
            "It will first be used in the Halcyon M1 electric car."
        ),
        qa_pairs=[
            ("Which company unveiled the Lumen Battery?", "Halcyon Energy"),
            ("How fast does the Lumen Battery charge to 80 percent?", "8 minutes"),
            ("Which car will first use the Lumen Battery?", "the Halcyon M1"),
        ],
    ),
    Document(
        doc_id="d08",
        title="The Republic of Aether",
        text=(
            "The Republic of Aether is an island nation in the North Sea. "
            "Its capital is Port Aether, and its population is 1.9 million. "
            "Its currency is the aether crown. "
            "The nation gained independence in 1904."
        ),
        qa_pairs=[
            ("What is the capital of Aether?", "Port Aether"),
            ("What is the currency of Aether?", "the aether crown"),
            ("When did Aether gain independence?", "1904"),
        ],
    ),
    Document(
        doc_id="d09",
        title="Cipher Vault",
        text=(
            "Cipher Vault is a password manager released in 2024 by Kestrel Labs. "
            "It encrypts data with a 256-bit key and stores it on-device only. "
            "It supports 30 languages. "
            "Its subscription costs 2 euros per month."
        ),
        qa_pairs=[
            ("Which company released Cipher Vault?", "Kestrel Labs"),
            ("What key length does Cipher Vault use?", "256-bit"),
            ("How much does a Cipher Vault subscription cost?", "2 euros per month"),
        ],
    ),
    Document(
        doc_id="d10",
        title="The Oculus Array",
        text=(
            "The Oculus Array is a radio telescope completed in 2017 in Chile. "
            "It consists of 66 dishes spread over 3 kilometers. "
            "It discovered the repeating fast radio burst FRB 2019-X. "
            "Its primary frequency band is 1 to 4 gigahertz."
        ),
        qa_pairs=[
            ("Where was the Oculus Array completed?", "Chile"),
            ("How many dishes make up the Oculus Array?", "66"),
            ("What did the Oculus Array discover?", "the repeating fast radio burst FRB 2019-X"),
        ],
    ),
    Document(
        doc_id="d11",
        title="Nimbus Cloud",
        text=(
            "Nimbus Cloud is a computing service launched in 2021 by Strata Systems. "
            "It offers virtual machines with up to 256 gigabytes of memory. "
            "Its data centers run on 92 percent renewable energy. "
            "Its cheapest tier is called Nimbus Lite."
        ),
        qa_pairs=[
            ("Which company launched Nimbus Cloud?", "Strata Systems"),
            ("How much memory do Nimbus virtual machines support?", "256 gigabytes"),
            ("What is the cheapest Nimbus tier called?", "Nimbus Lite"),
        ],
    ),
    Document(
        doc_id="d12",
        title="The Halcyon Accord",
        text=(
            "The Halcyon Accord is a trade agreement signed in 2020 among 11 countries. "
            "It removes tariffs on 90 percent of agricultural goods. "
            "It took effect on January 1, 2023. "
            "Disputes are settled by the Pacific Trade Tribunal."
        ),
        qa_pairs=[
            ("How many countries signed the Halcyon Accord?", "11"),
            ("When did the Halcyon Accord take effect?", "January 1, 2023"),
            ("Which body settles disputes under the Accord?", "the Pacific Trade Tribunal"),
        ],
    ),
]


def build_stream(num_documents: int) -> List[Document]:
    """Return the first `num_documents` documents of the built-in corpus."""
    if num_documents > len(_CORPUS):
        raise ValueError(
            f"requested {num_documents} documents but corpus has only {len(_CORPUS)}"
        )
    return _CORPUS[:num_documents]


def get_general_probe() -> List[Tuple[str, str]]:
    return list(GENERAL_PROBE)
