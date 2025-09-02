#!/usr/bin/env python3
# -*- coding:utf-8 -*-
###################################################
#      Filename: get_bedrock_client.py
#        Author: lzw.whu@gmail.com
#       Created: 2025-09-02 16:08:33
# Last Modified: 2025-09-02 16:09:01
###################################################
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

from collections.abc import Mapping

import boto3
from botocore.config import Config

from dify_plugin.errors.model import InvokeBadRequestError


def get_bedrock_client(service_name: str, credentials: Mapping[str, str]):
    region_name = credentials.get("aws_region")
    if not region_name:
        raise InvokeBadRequestError("aws_region is required")
    client_config = Config(region_name=region_name)
    bedrock_proxy_url = credentials.get("bedrock_proxy_url")
    if bedrock_proxy_url:
        client_config.proxies = {'http': 'http://' + bedrock_proxy_url, 'https': 'http://' + bedrock_proxy_url}
    aws_access_key_id = credentials.get("aws_access_key_id")
    aws_secret_access_key = credentials.get("aws_secret_access_key")

    if aws_access_key_id and aws_secret_access_key:
        # use aksk to call bedrock
        client = boto3.client(
            service_name=service_name,
            #config=client_config,
            region_name=region_name,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
        )
    else:
        # use iam without aksk to call
        client = boto3.client(service_name=service_name, config=client_config)

    return client
