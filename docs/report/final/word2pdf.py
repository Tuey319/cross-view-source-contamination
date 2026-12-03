"""Convert a .docx to PDF with Microsoft Word (COM), updating fields (TOC, captions) first."""
import sys
from pathlib import Path
import win32com.client

src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
word = win32com.client.DispatchEx("Word.Application")
word.Visible = False
word.DisplayAlerts = 0
try:
    doc = word.Documents.Open(str(src), ReadOnly=False, AddToRecentFiles=False)
    doc.Fields.Update()
    for toc in doc.TablesOfContents:
        toc.Update()
    for tof in doc.TablesOfFigures:
        tof.Update()
    if len(sys.argv) > 3:            # also save the field-updated docx
        doc.SaveAs2(str(Path(sys.argv[3]).resolve()), FileFormat=16)
    doc.ExportAsFixedFormat(str(dst), ExportFormat=17)
    print("pages", doc.ComputeStatistics(2))
    doc.Close(SaveChanges=0)
finally:
    word.Quit()
