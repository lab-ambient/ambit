"""CI must execute integration tests, not silently skip their prerequisites."""
import sys
import xml.etree.ElementTree as ET
root = ET.parse(sys.argv[1]).getroot()
cases = root.findall('.//testcase')
if not cases or any(case.find('skipped') is not None for case in cases):
    raise SystemExit('Conformance suite must run without skipped tests')
print(f'All {len(cases)} cases executed')
