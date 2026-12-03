"""Generate object-specific, short-lived AWS S3 upload links on the controller."""

import datetime as dt
import hashlib
import hmac
import json
import sys
from urllib.parse import quote

REGION = "us-east-1"
HOST = "casmi26-compute.s3.us-east-1.amazonaws.com"
PREFIX = "siclink/innovative1/2026-12-03/exp70-recovery/"


def url(credential, filename, now):
    day = now.strftime("%Y%m%d")
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    scope = day + "/" + REGION + "/s3/aws4_request"
    path = "/" + quote(PREFIX + filename, safe="/-_.~")
    signed = "host;x-amz-server-side-encryption"
    headers = f"host:{HOST}\nx-amz-server-side-encryption:AES256\n"
    params = {"X-Amz-Algorithm": "AWS4-HMAC-SHA256",
              "X-Amz-Credential": credential["AccessKeyId"] + "/" + scope,
              "X-Amz-Date": stamp, "X-Amz-Expires": "4800", "X-Amz-SignedHeaders": signed}
    if credential.get("SessionToken"):
        params["X-Amz-Security-Token"] = credential["SessionToken"]
    query = "&".join(f"{quote(k,safe='-_.~')}={quote(v,safe='-_.~')}" for k,v in sorted(params.items()))
    canonical = f"PUT\n{path}\n{query}\n{headers}\n{signed}\nUNSIGNED-PAYLOAD"
    message = f"AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{hashlib.sha256(canonical.encode()).hexdigest()}"
    key = ("AWS4"+credential["SecretAccessKey"]).encode()
    for value in (day,REGION,"s3","aws4_request"):
        key = hmac.digest(key,value.encode(),"sha256")
    signature = hmac.new(key,message.encode(),"sha256").hexdigest()
    return f"https://{HOST}{path}?{query}&X-Amz-Signature={signature}"


if __name__=="__main__":
    credentials=json.load(sys.stdin)
    now=dt.datetime.now(dt.timezone.utc)
    for f in range(2):
        for phase in ("outer","inner"):
            print(url(credentials,f"fold{f}_{phase}.tar",now))
