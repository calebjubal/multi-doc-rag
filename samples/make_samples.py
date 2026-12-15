"""Build two short policy PDFs for a fictional company. Needs: pip install reportlab"""
from pathlib import Path

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

DOCS = {
    "remote_work_policy.pdf": [
        ("Working from home", "Employees can work from home up to 8 days a month. Agree the days with your manager "
         "by the 25th of the month before. New joiners can start after their first 60 days."),
        ("Equipment", "The company lends a laptop, a monitor and a headset. A one-time allowance of INR 12,000 covers "
         "a desk or chair. Keep the receipt and claim within 30 days of buying it."),
        ("Working abroad", "You can work from another country for up to 15 days a year. Ask HR at least 30 days before "
         "you travel so that tax and visa rules can be checked."),
    ],
    "travel_policy.pdf": [
        ("Booking travel", "Book flights at least 14 days ahead through the travel desk. Economy class applies to all "
         "flights under 6 hours."),
        ("Hotels and meals", "The hotel limit is INR 6,500 per night in metro cities and INR 4,500 elsewhere. The meal "
         "allowance is INR 1,500 a day. Alcohol is not covered."),
        ("Getting paid back", "Submit expense claims within 15 days of returning. Approved claims are paid with the "
         "next salary. Claims above INR 50,000 also need approval from the finance head."),
    ],
}
styles = getSampleStyleSheet()
styles["BodyText"].fontSize, styles["BodyText"].leading = 12, 18
for name, pages in DOCS.items():
    story = []
    for i, (title, body) in enumerate(pages):
        story += [PageBreak()] if i else []
        story += [Paragraph(title, styles["Title"]), Spacer(1, 12), Paragraph(body, styles["BodyText"]),
                  Spacer(1, 24), Paragraph("Sample document for a fictional company.", styles["Italic"])]
    SimpleDocTemplate(str(Path(__file__).parent / name), title=name).build(story)
