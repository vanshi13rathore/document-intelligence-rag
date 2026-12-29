"""Authored sample content for the read-only public demo.

The demo PDF is generated from code so no personal document is needed in the
repository or in the public Pinecone namespace.
"""

from __future__ import annotations

import pymupdf

from app.config import DEMO_DOCUMENT_FILENAME

DEMO_TITLE = "Northstar Community Library - Public Demo Handbook"
DEMO_AUTHOR = "Document Intelligence RAG demo"

DEMO_PAGES: tuple[str, ...] = (
    """Northstar Community Library - Public Demo Handbook

This handbook is a fictional sample document created for the public demo of the Document Intelligence RAG project. All names, places, prices, and policies in this document are invented examples.

About the library
The Northstar Community Library is located at 42 Harbor Street in the fictional city of Riverton. The library serves visitors of all ages and offers books, films, study rooms, public computers, printing, and community programs.

Opening hours
Monday to Thursday: 9:00 AM to 8:00 PM.
Friday and Saturday: 9:00 AM to 5:00 PM.
Sunday: closed.
The library is also closed on public holidays.

Membership
Library membership is free for residents of Riverton. Bring a photo ID and proof of address to the front desk. Visitors who are not residents can request a guest membership for 30 days for a fee of 15 dollars. A guest membership allows borrowing and access to public computers, but does not include museum passes.

Borrowing limits
A member can borrow up to 10 books, 3 DVDs, and 2 museum passes at the same time. Books are loaned for 21 days. DVDs are loaned for 7 days. Museum passes are loaned for 3 days. The library does not charge a deposit for borrowing.""",
    """Returns and renewals

Return books, DVDs, and museum passes at the front desk during opening hours or at the outdoor book drop near the Harbor Street entrance. The book drop is open at all times. Museum passes must be returned to the front desk inside a protective envelope and cannot be placed in the book drop.

Most items can be renewed up to two times if no other member has reserved them. Renew online through the library catalog or call the front desk. Museum passes cannot be renewed. An item that is already overdue cannot be renewed.

Fees
The late fee is 0.25 dollars per item per day. The maximum late fee for one item is 10 dollars. If an item is lost or damaged beyond repair, the member pays the replacement cost of the item plus a 5 dollar processing fee. Fees can be paid at the front desk by card or cash. The library does not charge late fees for children's books.

Study rooms
The library has four study rooms. Members can reserve a study room online up to 7 days in advance. Each reservation is for a 2-hour slot. A member may hold at most 2 reservations per week. Study room 3 has a large display screen and can seat 8 people. The other study rooms seat 4 people and have a whiteboard. Study rooms are free to use. If a member arrives more than 15 minutes late, the room may be given to another visitor.""",
    """Printing, computers, and Wi-Fi

The library has 12 public computers on the second floor. Visitors can get a guest computer pass at the front desk with a photo ID. Members can sign in with their library card. Computer sessions last up to 60 minutes and can be extended when no one is waiting.

Printing is available on the second floor. Black-and-white printing costs 0.10 dollars per page. Color printing costs 0.50 dollars per page. Members receive their first 5 black-and-white pages free each day. Scanning is free, but visitors must bring their own USB drive to save files.

Free Wi-Fi is available throughout the building. The network name is NorthstarGuest. No password is required. The library asks visitors to use headphones when listening to audio or watching videos.

Accessibility and support
The building has an elevator, accessible restrooms, and automatic entrance doors. A screen reader station with a large monitor and text-to-speech software is available on the second floor. Visitors can ask staff at the front desk for help using the station. For homebound members, the library offers a home delivery service that delivers up to 5 books every 2 weeks. Ask the front desk to request home delivery.

Children and family programs
Story time for children aged 3 to 5 takes place every Wednesday at 10:00 AM in the community room. Family craft hour is on the first Saturday of each month at 2:00 PM. Children under 8 years old must stay with an adult while in the library.

Contact
For questions about this fictional demo handbook, visit the front desk. This document is used only as sample content for the Document Intelligence RAG portfolio demo.""",
)


def build_demo_pdf() -> bytes:
    """Create the small authored PDF used by the public demo namespace."""
    document = pymupdf.open()
    try:
        for text in DEMO_PAGES:
            page = document.new_page(width=595, height=842)
            result = page.insert_textbox(
                pymupdf.Rect(50, 50, 545, 792),
                text,
                fontsize=10.5,
                fontname="helv",
                lineheight=1.35,
            )
            if result < 0:
                raise ValueError("Demo handbook text does not fit on its page.")
        return document.tobytes(garbage=4, deflate=True, no_new_id=True)
    finally:
        document.close()
