from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

from soh.release.check_release import REPO, check_supervisor_report


def test_release_rejects_changed_heldout_metric_in_valid_word_file(tmp_path):
    source = REPO / "benchmarks/reports/SoH_ensembles_supervisor.docx"
    target = tmp_path / "report.docx"
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(source) as src, ZipFile(target, "w") as output:
        for item in src.infolist():
            contents = src.read(item)
            if item.filename == "word/document.xml":
                root = ElementTree.fromstring(contents)
                table = next(t for t in root.findall(".//w:tbl", ns)
                             if "".join(t.find("w:tr/w:tc", ns).itertext()) == "Режим XJTU")
                cell = table.findall("w:tr", ns)[-1].findall("w:tc", ns)[-1]
                cell.find(".//w:t", ns).text = "9,9999"
                contents = ElementTree.tostring(root, encoding="utf-8")
            output.writestr(item, contents)
    with pytest.raises(ValueError, match="XJTU held-out test table"):
        check_supervisor_report(target, REPO)
