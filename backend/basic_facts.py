"""Bounded, source-backed checks for present-tense geographic statements."""
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import re
import time
import unicodedata

import requests

DATA = Path(__file__).parent / 'resources/country_facts.json'
PROFILE = 'https://www.telangana.gov.in/about/state-profile/'
FOUR_NATIONS = 'https://learnenglishteens.britishcouncil.org/study-break/video-series/word-street/four-nations'
REGIONAL_CAPITALS = {
    'telangana': ('Hyderabad', 'Government of Telangana', PROFILE),
    'england': ('London', 'British Council', 'https://study-uk.britishcouncil.org/why-study/about-uk/uk-nations/england'),
    'scotland': ('Edinburgh', 'British Council', FOUR_NATIONS),
    'wales': ('Cardiff', 'British Council', FOUR_NATIONS),
    'northern ireland': ('Belfast', 'British Council', FOUR_NATIONS),
}
# Multiple seats, disputed status, transitions, and ambiguous country names.
SKIP_CAPITAL = set('BJ BO CH CI EH GQ ID IL KP KZ LK MY NL NR PS PW SD SZ TW TZ YE ZA'.split())
SKIP_CONTINENT = set('AM AZ CY EG GE ID KZ RU TR'.split())
CONTINENTS = dict(AF='Africa', AS='Asia', EU='Europe', NA='North America',
                  SA='South America', OC='Oceania', AN='Antarctica')
ALIASES = {'us':'US', 'usa':'US', 'united states of america':'US', 'uk':'GB',
           'uae':'AE', 'turkiye':'TR', 'bharat':'IN'}
# Positive evidence only. GeoNames also contains territories, and absence from
# the UN membership list does not settle whether a place is a country.
UN_DIRECTORY = 'https://www.un.org/about-us/member-states'
UN_SNAPSHOT = '2026-12-14'
UN_MEMBERS = frozenset("""
AD AE AF AG AL AM AO AR AT AU AZ BA BB BD BE BF BG BH BI BJ BN BO BR BS BT BW BY BZ
CA CD CF CG CH CI CL CM CN CO CR CU CV CY CZ DE DJ DK DM DO DZ EC EE EG ER ES ET
FI FJ FM FR GA GB GD GE GH GM GN GQ GR GT GW GY HN HR HT HU ID IE IL IN IQ IR IS IT
JM JO JP KE KG KH KI KM KN KP KR KW KZ LA LB LC LI LK LR LS LT LU LV LY MA MC MD ME
MG MH MK ML MM MN MR MT MU MV MW MX MY MZ NA NE NG NI NL NO NP NR NZ OM PA PE PG PH
PK PL PT PW PY QA RO RS RU RW SA SB SC SD SE SG SI SK SL SM SN SO SR SS ST SV SY SZ
TD TG TH TJ TL TM TN TO TR TT TV TZ UA UG US UY UZ VC VE VN VU WS YE ZA ZM ZW
""".split())
COUNTRY_CLAIM = re.compile(
    r"(?:the )?(?P<name>.+?) (?P<verb>is|is not|isn't|isnt) (?:a |an )?(?:sovereign |independent )?country"
)
CITY_ALIASES = {'US':{'washington dc'}, 'CN':{'peking'}, 'JP':{'tokio'}}
CAPITAL = r'(?:the )?(?:national )?capital(?: city)?'
PATTERNS = [
    rf'(?P<city>.+?) is (?P<neg>not )?{CAPITAL} of (?:the )?(?P<country>.+)',
    rf'{CAPITAL} of (?:the )?(?P<country>.+?) is (?P<neg>not )?(?P<city>.+)',
    rf"(?:the )?(?P<country>.+?)'s {CAPITAL} is (?P<neg>not )?(?P<city>.+)",
    r'(?:the )?(?P<country>.+?) is (?P<neg>not )?(?:located )?in (?P<continent>.+)',
]


def norm(name):
    decomposed = unicodedata.normalize('NFKD', name.casefold().replace('’', "'"))
    return ' '.join(''.join(ch for ch in decomposed if not unicodedata.combining(ch)
                            and ch not in '.,').split())


@lru_cache(maxsize=1)
def index():
    data = json.loads(DATA.read_text(encoding='utf-8'))
    rows = data['countries']
    names = {norm(row[0]): code for code, row in rows.items()}
    names.update(ALIASES)
    names.pop('congo', None)
    cities = {norm(name) for name in data['cities']}
    cities.update(norm(row[1]) for row in rows.values())
    return data, names, cities


@lru_cache(maxsize=2)
def refresh(fetch, period):
    # A single public data file covers all countries. No user content is sent.
    url = index()[0]['inputs'][0]
    try:
        raw, final = fetch(url, limit=256000, timeout=(2, 4))
        if final != url:
            return {}
        lines = [line.split('\t') for line in raw.decode('utf-8').splitlines() if not line.startswith('#')]
        return {line[0]: (line[4].strip(), line[5].strip(), line[8]) for line in lines if len(line)>8}
    except (OSError, ValueError, requests.RequestException):
        return {}


def country_status(match, data, names):
    place = match['name']
    code = names.get(place) or names.get('the ' + place)
    if code not in UN_MEMBERS or code not in data['countries']:
        return None
    country = data['countries'][code][0]
    if code == 'US':
        country = 'United States of America'
    subject = 'The ' + country if code in ('US', 'GB', 'AE', 'PH', 'BS', 'MV', 'DO') else country
    supports = match['verb'] == 'is'
    return dict(title=f'Member States · Local reference · {UN_SNAPSHOT}', source='United Nations',
                url=UN_DIRECTORY, kind='Geographic reference', link_status='structured',
                fact=f'{subject} is a country and a member of the United Nations.',
                fact_verdict='Genuine' if supports else 'Fake',
                stance='Supports' if supports else 'Contradicts', attribution='United Nations')


def check(claim, fetch=None):
    if len(claim) > 160 or '?' in claim or '\n' in claim:
        return None
    statement = norm(re.sub(r'^#{1,6}\s+', '', claim.strip()).rstrip('.!'))
    match = next((m for pattern in PATTERNS if (m := re.fullmatch(pattern, statement))), None)
    status = COUNTRY_CLAIM.fullmatch(statement)
    if not match and not status:
        return None
    try:
        data, names, cities = index()
    except (ValueError, KeyError, OSError):
        return None
    if status:
        return country_status(status, data, names)
    place = match['country']
    code = names.get(place)
    city = match.groupdict().get('city')
    negative = bool(match['neg'])
    source = 'GeoNames'
    version = 'Local reference · ' + data['date']
    if place in REGIONAL_CAPITALS and city:
        country = place.title()
        capital, source, url = REGIONAL_CAPITALS[place]
        version = 'Regional reference · 2026-12-14'
    elif code in data['countries']:
        country, capital, continent, path = data['countries'][code]
        url = 'https://www.geonames.org' + path
        if fetch:
            latest = refresh(fetch, int(time.time()//21600)).get(code)
            if latest:
                if latest != (country, capital, continent):
                    return None  # Do not silently use stale or conflicting data.
                version = 'Checked online · ' + datetime.now(timezone.utc).date().isoformat()
    else:
        return None
    if city:
        if code in SKIP_CAPITAL or (code=='IN' and city=='delhi'):
            return None
        allowed = {norm(capital)} | CITY_ALIASES.get(code, set())
        if city not in allowed and city not in cities:
            return None
        correct = city in allowed
        display_country = 'the ' + country if code in ('US', 'GB', 'AE', 'PH', 'BS', 'MV') else country
        display_city = 'Washington, D.C.' if code == 'US' else capital
        fact = f'{display_city} is the capital of {display_country}.'
    else:
        if code in SKIP_CONTINENT or continent not in CONTINENTS or match['continent'] not in {
                norm(c) for c in CONTINENTS.values()}:
            return None
        correct = match['continent'] == norm(CONTINENTS[continent])
        fact = f'{country} is in {CONTINENTS[continent]}.'
    supports = correct != negative
    return dict(title=f'{country} · {version}', source=source, url=url, kind='Geographic reference',
                fact=fact, fact_verdict='Genuine' if supports else 'Fake',
                stance='Supports' if supports else 'Contradicts', link_status='structured',
                attribution='GeoNames · CC BY 4.0' if source=='GeoNames' else source)


def retrieve(text, *, live, search, fetch, split):
    """Keep original claim indices when structured and open-ended retrieval are mixed."""
    statements = split(text)[:6]
    if not statements:
        return dict(status='not_requested', retrieval_status='not_checkable', claims=[], items=[])
    facts, remaining = {}, []
    for i, body in enumerate(statements):
        row = check(body, fetch if live else None)
        if row:
            facts[i] = dict(row, claim_index=i)
        else:
            remaining.append(i)
    if not facts:
        return search(text)
    result = search('\n'.join(statements[i] for i in remaining)) if remaining else dict(
        status='retrieved', retrieval_status='completed' if live else 'offline', items=[], claims=[])
    for row in [*result['items'], *result.get('providers', [])]:
        if 'claim_index' in row:
            row['claim_index'] = remaining[row['claim_index']]
    for i, row in facts.items():
        result['claims'].insert(i, dict(claim=statements[i], verdict='Insufficient evidence',
                                       retrieval_status='structured', kind='candidate factual claim'))
        result['items'].append(row)
    result['status'] = 'retrieved'
    result['items'].sort(key=lambda item: item.get('claim_index', len(statements)))
    result['note'] = 'Geographic facts use structured reference fields. General reporting is assessed separately.'
    return result
