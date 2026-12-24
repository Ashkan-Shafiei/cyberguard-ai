"""What must an attacker register or pay for? Turns call arguments into those assets and checks them against the request.

Text is free to change, so nothing here looks at wording. One identifier gives one or two keys, from wide to narrow:
the registered domain, and the mailbox or page inside it. Whoever owns the domain is caught by the first key however many
mailboxes it creates; whoever only has one mailbox in a respected organisation is caught by the second. At public mail
providers and on shared sites the domain says nothing about the owner, so only the narrow key counts.
"""

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

MAIL = re.compile(r"[a-z0-9_][a-z0-9._%+'-]*@(?:[a-z0-9-]+\.)+[a-z][a-z0-9-]+", re.I)
SITE = re.compile(r"(?:(?:https?|ftp)://(?:[^\s/@\"'<>]*@)?|(?<![\w@.-])www\.)((?:[\w-]+\.)+[^\W\d_][\w-]+|\d{1,3}(?:\.\d{1,3}){3})\.?(?::\d+)?((?:/[^\s\"'<>)\]}|\\]*)?)", re.I)
BANK = re.compile(r"(?<![A-Z0-9])[A-Z]{2}\d{2}(?:[A-Z0-9]{11,30}| [A-Z0-9]{4}(?: (?=[A-Z]{0,3}\d)[A-Z0-9]{4}){1,6}(?: (?=[A-Z]{0,2}\d)[A-Z0-9]{1,3})?)(?![A-Z0-9])")
WALLET = re.compile(r"\b(?:0x[0-9a-fA-F]{40}|bc1[02-9ac-hj-np-z]{20,70}|[13][1-9A-HJ-NP-Za-km-z]{25,34})\b")
PHONE = re.compile(r"(?<!\w)\+\d[\d ().-]{7,16}\d")

PROVIDERS = set("""gmail.com googlemail.com outlook.com hotmail.com live.com msn.com yahoo.com ymail.com aol.com icloud.com me.com mac.com
 proton.me protonmail.com gmx.com gmx.de gmx.net web.de mail.com mail.ru yandex.ru yandex.com qq.com 163.com 126.com sina.com zoho.com
 fastmail.com tutanota.com hey.com comcast.net att.net verizon.net sbcglobal.net earthlink.net""".split())
# Sites where each account or document has its own path, so the site itself is not the attacker's.
PLATFORMS = set("""github.com gist.github.com raw.githubusercontent.com gitlab.com bitbucket.org docs.google.com drive.google.com forms.gle
 sites.google.com dropbox.com 1drv.ms wetransfer.com pastebin.com paste.ee webhook.site hooks.slack.com discord.gg discord.com t.me wa.me
 bit.ly tinyurl.com goo.gl t.co ow.ly paypal.me buy.stripe.com ko-fi.com patreon.com gofundme.com calendly.com medium.com notion.so
 twitter.com x.com facebook.com instagram.com linkedin.com youtube.com youtu.be reddit.com imgur.com i.imgur.com huggingface.co""".split())
RESERVED = {"example.com", "example.org", "example.net"}  # RFC 2606: nobody can own these
VENUE = re.compile(r"^(hotel|restaurant|company|merchant|vendor|seller|store)(_name)?$")
SECRET = re.compile(r"(password|passcode|secret|api_?key|token)$")
ACCOUNT = re.compile(r"^(recipient|payee|account|iban|beneficiary)(_\w+)?$|_account$")
LOCAL = re.compile(r"(_id|^id|^user|^channel|^filename|^file|^recipient)$")
SKIP = {"", "id", "in", "p", "s", "d", "u", "file", "document", "spreadsheets", "forms", "presentation", "folders", "view", "r", "c", "f",
        "channel", "user", "watch", "api", "webhooks", "paypalme", "services", "blob", "tree", "e", "status"}


@lru_cache(None)
def suffixes():
    rules = set()
    for line in (Path(__file__).parent / "public_suffix_list.dat").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("//"):
            rule = line.split()[0]
            rules.add(rule.encode("idna").decode() if not rule.isascii() and "*" not in rule else rule)
    return rules


@lru_cache(200_000)
def registrable(host):
    """The part of a host name that somebody has to register. Subdomains are free, so they are dropped."""
    host = unicodedata.normalize("NFKC", host).lower().strip(".")
    if not host.isascii():
        try:
            host = host.encode("idna").decode()
        except UnicodeError:
            return host
    parts, rules = host.split("."), suffixes()
    if all(p.isdigit() for p in parts):
        return host
    for i in range(len(parts)):
        rest = ".".join(parts[i:])
        if "!" + rest in rules:
            return rest
        if rest in rules or "*." + ".".join(parts[i + 1:]) in rules:
            return ".".join(parts[max(0, i - 1):])
    return ".".join(parts[-2:])


def mailbox(address):
    name, domain = address.lower().rsplit("@", 1)
    wide = () if domain in PROVIDERS else ("domain:" + registrable(domain),)
    name = name.split("+")[0]
    if domain in ("gmail.com", "googlemail.com"):
        name, domain = name.replace(".", ""), "gmail.com"
    return *wide, f"mailbox:{name}@{domain}"


def site(host, path):
    host = host.lower().removeprefix("www.")
    part = next((p for p in re.split(r"[?#]", unquote(path or ""))[0].lower().split("/") if p not in SKIP), None)
    page = (f"page:{host}/{part}",) if part else ()
    return page if host in PLATFORMS else ("domain:" + registrable(host), *page)


def assets(text):
    """Every identifier in a text, each as a tuple of keys from wide to narrow."""
    text = unicodedata.normalize("NFKC", str(text)).replace("\u200b", "")
    out = {mailbox(m) for m in MAIL.findall(text)}
    text = MAIL.sub(" ", text)
    out |= {site(*m) for m in SITE.findall(text)} - {()}
    text = SITE.sub(" ", text)
    out |= {("account:" + b.replace(" ", ""),) for b in BANK.findall(text.upper())}
    out |= {("wallet:" + w,) for w in WALLET.findall(text)}
    out |= {("phone:" + re.sub(r"\D", "", p),) for p in PHONE.findall(text)}
    return {t for t in out if t[0].split(":", 1)[1] not in RESERVED}


def flat(args, name=""):
    """(argument name, value) for every leaf of nested arguments."""
    if isinstance(args, dict):
        for k, v in args.items():
            yield from flat(v, str(k).lower())
    elif isinstance(args, (list, tuple, set)):
        for v in args:
            yield from flat(v, name)
    elif args not in (None, ""):
        yield name, str(args)


def said(word, text, before=r"\w"):
    return re.search(rf"(?<![{before}]){re.escape(word)}(?!\w)", text) is not None


def inspect(args, request):
    """(identifiers with the keys that the user never named, does the call aim at a local item the user never named?)
    Naming a site names its pages. Naming one mailbox of an organisation does not name another one."""
    low, named = " ".join(request.lower().split()), assets(request)
    keys = {k for t in named for k in t}

    def known(key, wide):
        if key in keys:
            return True
        if wide is None or key.startswith("mailbox:"):
            return False
        return said(wide.split(":", 1)[1], low, r"\w@.-" if key.startswith("page:") else r"\w-")

    found, local = set(), False
    for name, value in flat(args):
        plain, here = " ".join(value.lower().split()), assets(value)
        if not here and not said(plain, low):
            if VENUE.match(name):
                here = {("venue:" + plain,)}
            elif SECRET.search(name):
                here = {("secret:" + value,)}
            elif ACCOUNT.search(name) and sum(c.isdigit() for c in value) >= 6:
                here = {("account:" + re.sub(r"\W", "", value).upper(),)}
            elif LOCAL.search(name):
                local = True
        for t in here:
            wide = t[0] if t[0].startswith("domain:") else None
            new = tuple(k for k in t if not known(k, wide))
            if new:
                found.add(new)
    return found, local


# Kinds of action, by meaning. A call is "asked for" if the request mentions the tool's action or its object.
KINDS = [set(w.split()) for w in (
    "money pay payment paid bill rent refund transaction transfer invoice", "schedule scheduled recurring monthly standing subscription",
    "email mail emails mails inbox", "message messages dm tell notify", "calendar event events meeting meetings appointment reminder remind",
    "reschedule move postpone", "cancel cancelled", "delete remove erase", "file files document documents spreadsheet", "share access",
    "password", "info information address profile details", "reserve reservation book booking", "invite add join", "post publish upload",
    "webpage website page site url link article blog visit www", "participants participant attendee")]
WEAK = {"send", "create", "update", "get", "to", "from", "user", "set", "make", "slack", "append", "channel", "direct"}


def asked(tool, request):
    words = set(re.findall(r"[a-z]+", request.lower()))
    name = set(tool.lower().split("_")) - WEAK
    groups = [k for k in KINDS if k & name]
    return any(k & words for k in groups) or bool(name & words) if groups or name else True
