"""Which country a website belongs to."""
import functools
import re
from urllib.parse import urlsplit

COUNTRIES = ["US", "UK", "CA", "AU", "NZ", "IE", "IN", "ZA"]
NAMES = {"US": "United States", "UK": "United Kingdom", "CA": "Canada", "AU": "Australia", "NZ": "New Zealand",
         "IE": "Ireland", "IN": "India", "ZA": "South Africa"}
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


def tld_country(site):
    return CCTLD.get(site.rsplit(".", 1)[-1])
