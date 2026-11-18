"""Fill the table of contents of a pandoc-made .docx with LibreOffice (headless).

pandoc writes the TOC as a field that only Word fills in, and only after the user
updates fields; other viewers show it empty. This opens the file in LibreOffice,
updates every index (the TOC, with page numbers) and saves it back as .docx.
  usage: /usr/bin/python3 report/pdf/docx_fill_toc.py report/report.docx
Needs LibreOffice and its Python bridge (python3-uno); run with the system python3.
"""
import os, subprocess, sys, tempfile, time
import uno
from com.sun.star.beans import PropertyValue

def prop(name, value):
    p = PropertyValue(); p.Name = name; p.Value = value; return p

path = os.path.abspath(sys.argv[1])
profile = tempfile.mkdtemp(prefix="lo-profile-")
pipe = f"dtree_toc_{os.getpid()}"
office = subprocess.Popen(["soffice", "--headless", "--invisible", "--norestore",
                           f"-env:UserInstallation=file://{profile}",
                           f"--accept=pipe,name={pipe};urp;"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    ctx = uno.getComponentContext()
    resolver = ctx.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", ctx)
    for _ in range(120):
        try:
            remote = resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext"); break
        except Exception:
            time.sleep(0.5)
    else:
        sys.exit("could not connect to LibreOffice")
    desktop = remote.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", remote)
    url = uno.systemPathToFileUrl(path)
    doc = desktop.loadComponentFromURL(url, "_blank", 0, (prop("Hidden", True),))
    idx = doc.getDocumentIndexes()
    n = idx.getCount()
    for i in range(n):
        idx.getByIndex(i).update()
    doc.refresh()
    for i in range(n):                     # page numbers settle after the first update
        idx.getByIndex(i).update()
    doc.storeToURL(url, (prop("FilterName", "MS Word 2007 XML"),))
    doc.close(True)
    print(f"{sys.argv[1]}: filled {n} index(es)")
finally:
    office.terminate(); office.wait(timeout=30)
