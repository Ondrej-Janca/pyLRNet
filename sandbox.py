def escape_dn_component(s: str) -> str:
    """
    Escape a single RDN component per RFC 4514.
    Escapes: , + " \ < > ; =
    Also escapes leading/trailing spaces and leading '#'.
    """
    if s is None:
        return ""
    # Escape special characters everywhere
    specials = {',', '+', '"', '\\', '<', '>', ';', '='}
    out = []
    for ch in s:
        out.append('\\' + ch if ch in specials else ch)
    escaped = ''.join(out)

    # Escape leading space or leading '#'
    if escaped and (escaped[0] == ' ' or escaped[0] == '#'):
        escaped = '\\' + escaped
    # Escape trailing space
    if escaped.endswith(' '):
        escaped = escaped[:-1] + '\\ '

    return escaped


def convert_canonical_to_dn(canonical: str) -> str:
    """
    Convert a canonical name like:
      'companyname.local/Computers/Office, PCs/Standard 2019'
    into a DN like:
      'OU=Standard 2019,OU=Office\\, PCs,OU=Computers,DC=companyname,DC=local'
    """
    if not canonical or '/' not in canonical:
        # If only a bare domain is provided, return DC=... form
        domain = canonical.strip() if canonical else ""
        dn_domain = ','.join(f'DC={part}' for part in domain.split('.') if part)
        return dn_domain

    domain, ou_path = canonical.split('/', 1)
    dn_domain = ','.join(f'DC={part}' for part in domain.split('.') if part)

    ou_parts = [p for p in ou_path.split('/') if p]
    # Build from innermost to outermost OU
    rdn_parts = [f'OU={escape_dn_component(p)}' for p in reversed(ou_parts)]
    return (','.join(rdn_parts + [dn_domain]) if rdn_parts else dn_domain)


print(convert_canonical_to_dn("zsblizejov.local/Skola/Pocitace/Ucebny/Ucebna IT NEW 4,patro/Žákovská PC"))