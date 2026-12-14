"""Build local source retrieval from pinned public training annotations."""
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from training.prepare_review_index import records, original_url

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from hybrid_index import INDEX, build


def documents(rows):
    for row in rows:
        for question in row['questions'] or []:
            for answer in question['answers'] or []:
                url = original_url(answer['source_url'])
                text = (answer['answer'] or '').strip()
                if urlsplit(url).scheme in ('http','https') and urlsplit(url).hostname and len(text.split())>=5:
                    yield text[:1800],url


if __name__ == '__main__':
    rows = records('train')
    with tempfile.TemporaryDirectory(dir=INDEX.parent) as temp:
        path = Path(temp)/'index.db'
        print(build(path,documents(rows)), 'training passages')
        path.replace(INDEX)
