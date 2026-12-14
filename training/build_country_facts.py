"""Refresh the compact GeoNames index. Run from the repo root with python -m training.build_country_facts."""
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import re
from zipfile import ZipFile

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'backend/resources/country_facts.json'
BASE = 'https://download.geonames.org/export/dump/'


def build(country_data, city_archive, profiles):
    soup = BeautifulSoup(profiles, 'html.parser')
    links = {}
    for a in soup.select('a[href]'):
        match = re.fullmatch(r'/countries/([A-Z]{2})/[\w%-]+\.html', a['href'])
        if match:
            links[match[1]] = a['href']
    countries = {}
    for line in country_data.decode('utf-8').splitlines():
        if not line or line.startswith('#'):
            continue
        fields = line.split('\t')
        code = fields[0]
        if code in links and fields[5].strip():
            countries[code] = [fields[4].strip(), fields[5].strip(), fields[8], links[code]]
    cities = set()
    with ZipFile(io.BytesIO(city_archive)) as archive:
        for raw in archive.open('cities15000.txt'):
            row = raw.decode('utf-8').split('\t')
            if int(row[14]) >= 100000 or row[7] in ('PPLC', 'PPLA'):
                cities.add(row[2])
    if len(countries) < 220 or len(cities) < 5000:
        raise ValueError('Incomplete GeoNames extract')
    output = dict(source='GeoNames, CC BY 4.0. Selected country fields and city names.',
                  license='https://creativecommons.org/licenses/by/4.0/',
                  inputs=[BASE+'countryInfo.txt', BASE+'cities15000.zip', 'https://www.geonames.org/countries/'],
                  date=datetime.now(timezone.utc).date().isoformat(), countries=countries, cities=sorted(cities))
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(output, ensure_ascii=False, indent=1)+'\n', encoding='utf-8', newline='\n')
    print(len(countries), 'country profiles and', len(cities), 'city names')


if __name__ == '__main__':
    def get(url):
        response = requests.get(url, timeout=(5, 45))
        response.raise_for_status()
        return response.content
    build(get(BASE+'countryInfo.txt'), get(BASE+'cities15000.zip'), get('https://www.geonames.org/countries/'))
