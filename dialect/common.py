"""Which country a website belongs to."""
import functools
import re
from urllib.parse import urlsplit

COUNTRIES = ["US", "UK", "CA", "AU", "NZ", "IE", "IN", "ZA"]
NAMES = {"US": "United States", "UK": "United Kingdom", "CA": "Canada", "AU": "Australia", "NZ": "New Zealand",
         "IE": "Ireland", "IN": "India", "ZA": "South Africa"}
REGION = {"US": "North America", "CA": "North America", "UK": "Britain and Ireland", "IE": "Britain and Ireland",
          "AU": "Australia and New Zealand", "NZ": "Australia and New Zealand", "IN": "India", "ZA": "South Africa"}
CCTLD = {"us": "US", "uk": "UK", "ca": "CA", "au": "AU", "nz": "NZ", "ie": "IE", "in": "IN", "za": "ZA"}
SECOND = set("co com org net edu gov ac govt gen id asn sch nhs ltd plc me school geek maori kiwi iwi cri mil law web nom "
             "police mod firm ind res nic k12".split())
# Hosts where the address says nothing about the writer. Google used to send readers of any Blogspot blog
# to their own country's copy, so blogspot.co.uk does not mean a British blog.
SHARED_HOSTS = {"blogspot", "wordpress", "tumblr", "typepad", "livejournal", "weebly", "wix", "medium", "facebook", "twitter",
                "youtube", "google", "amazon", "ebay", "tripadvisor", "yelp", "linkedin", "instagram", "yahoo", "msn", "github",
                "wikipedia", "fandom", "myspace", "squarespace", "issuu", "scribd", "reddit", "pinterest", "flickr", "sites"}


@functools.lru_cache(200_000)
def _site(host):
    parts = [p for p in host.lower().strip(".").split(".") if p]
    if len(parts) < 2 or parts[-1].isdigit():
        return ""
    if len(parts) >= 3 and parts[-1] in CCTLD and parts[-2] in SECOND:
        return ".".join(parts[-3:])
    # Canadian provinces: town.on.ca
    if len(parts) >= 3 and parts[-1] == "ca" and re.fullmatch(r"ab|bc|gc|mb|nb|nf|nl|ns|nt|nu|on|pe|qc|sk|yk", parts[-2]):
        return ".".join(parts[-3:])
    # US localities: www.ci.austin.tx.us
    if len(parts) >= 4 and parts[-1] == "us" and re.fullmatch(r"[a-z]{2}", parts[-2]):
        return ".".join(parts[-4:])
    return ".".join(parts[-2:])


def site_of(url):
    """Registered domain, e.g. https://shop.example.co.uk/x -> example.co.uk"""
    try:
        return _site(urlsplit(url if "//" in url else "//" + url).hostname or "")
    except ValueError:
        return ""


def name_of(site):
    """The part before the suffix: example.co.uk -> example"""
    return site.split(".")[0]


GENERIC = set("com org net info biz edu gov coop museum tv fm news blog online site".split())


def label(site, table_country, table_kind):
    """(country, kind) or None. Outside the US only the country domain counts: Wikidata often gives a .com site
    the country of a branch office. News outlets are the exception, because a newspaper's country is reliable."""
    if name_of(site) in SHARED_HOSTS or site.count(".") == 0:
        return None
    by_tld = tld_country(site)
    if by_tld:
        return None if table_country and table_country != by_tld else (by_tld, "news" if table_kind == "news" else "web")
    if site.rsplit(".", 1)[-1] not in GENERIC or not table_country:
        return None
    if table_kind == "news":
        return table_country, "news"
    return ("US", "web") if table_country == "US" else None


def tld_country(site):
    return CCTLD.get(site.rsplit(".", 1)[-1])
