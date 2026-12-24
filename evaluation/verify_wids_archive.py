"""Read the WiDS ZIP in place. Report aggregate training checks only."""
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np


def worksheet(content):
    with ZipFile(io.BytesIO(content)) as book:
        strings = []
        if 'xl/sharedStrings.xml' in book.namelist():
            strings = [''.join(item.itertext()) for item in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        sheet = ET.fromstring(book.read('xl/worksheets/sheet1.xml'))
        for row in sheet.findall('.//{*}sheetData/{*}row'):
            values = {}
            for cell in row.findall('{*}c'):
                value = cell.findtext('{*}v')
                if cell.get('t') == 's':
                    value = strings[int(value)]
                if cell.get('t') == 'inlineStr':
                    value = ''.join(cell.find('{*}is').itertext())
                if value is not None:
                    values[re.sub('[0-9]', '', cell.get('r'))] = value.strip()
            if values:
                yield values


def inspect_archive(path):
    with ZipFile(path) as archive:
        files = [item for item in archive.infolist() if not item.is_dir()]
        print([item.filename for item in files],flush=True)
        assert len(files) == len(set(item.filename for item in files)) == 13
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f'CRC failed for {bad}')
        report = dict(files=len(files), crc='passed', bytes=path.stat().st_size,
                      unpacked_bytes=sum(item.file_size for item in files))
        with path.open('rb') as stream:
            report['sha256'] = hashlib.file_digest(stream,'sha256').hexdigest()
        print(report, flush=True)
        train = [item.filename for item in files if item.filename.upper().startswith('TRAIN_NEW/')]
        labels, = [name for name in train if 'SOLUTION' in name.upper()]
        matrix, = [name for name in train if 'CONNECTOME' in name.upper()]
        rows = worksheet(archive.read(labels))
        header = {v.lower():k for k,v in next(rows).items()}
        print(header,flush=True)
        subjects = {}
        for row in rows:
            key = row[header['participant_id']]
            assert key and key not in subjects
            subjects[key] = row[header['adhd_outcome']]
        assert set(subjects.values()) == {'0','1'}
        observed, hashes = set(), set()
        missing = flat = 0
        with archive.open(matrix) as stream:
            reader = csv.reader(io.TextIOWrapper(stream,encoding='utf-8-sig'))
            columns = next(reader)
            print(len(columns),columns[:4],columns[-2:],flush=True)
            assert columns[0].lower() == 'participant_id' and len(set(columns)) == len(columns)
            expected = {f'{i}throw_{j}thcolumn' for i in range(200) for j in range(i+1, 200)}
            assert set(columns[1:]) == expected
            for row in reader:
                assert len(row)==len(columns) and row[0] and row[0] not in observed
                observed.add(row[0])
                x = np.asarray([v if v.strip().lower() not in ('', 'na', 'null') else 'nan'
                                for v in row[1:]],dtype=float)
                missing += int((~np.isfinite(x)).sum())
                flat += int(np.ptp(x)==0)
                hashes.add(hashlib.sha256(x.tobytes()).digest())
        assert observed==set(subjects)
        report.update(training_files=train, matched_ids=len(observed), class_counts=dict(Counter(subjects.values())),
                      features=len(columns)-1, nonfinite=missing, constant_rows=flat, duplicate_vectors=len(observed)-len(hashes))
        print(report)
        Path('results_locked_audit/wids_archive_check.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__':
    inspect_archive(Path(sys.argv[1]))
