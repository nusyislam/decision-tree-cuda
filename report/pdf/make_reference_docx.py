"""Make the reference.docx used for report.docx from pandoc's default one.
  usage: python3 report/pdf/make_reference_docx.py OUT.docx
Changes: code in Courier New (pandoc's default Consolas is missing on many
non-Windows systems, which then fall back to a proportional font), and a
'Table Text' paragraph style (9 pt, tight spacing) that pdf/filter.lua applies
to table cells so wide tables fit the page without breaking words."""
import subprocess, sys, zipfile, io
out = sys.argv[1]
default = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                         capture_output=True, check=True).stdout
src = zipfile.ZipFile(io.BytesIO(default))
TABLE_TEXT = (
    '<w:style w:type="paragraph" w:customStyle="1" w:styleId="TableText">'
    '<w:name w:val="Table Text" /><w:basedOn w:val="Normal" /><w:qFormat />'
    '<w:pPr><w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto" /></w:pPr>'
    '<w:rPr><w:sz w:val="18" /><w:szCs w:val="18" /></w:rPr></w:style>')
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
    for item in src.infolist():
        data = src.read(item.filename)
        if item.filename == "word/styles.xml":
            s = data.decode()
            assert "Consolas" in s and "</w:styles>" in s
            s = s.replace("Consolas", "Courier New").replace("</w:styles>", TABLE_TEXT + "</w:styles>")
            data = s.encode()
        dst.writestr(item, data)
