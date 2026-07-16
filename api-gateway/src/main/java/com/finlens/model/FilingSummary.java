package com.finlens.model;

public record FilingSummary(
    String filingId,
    String company,
    String source,
    String status
) {}
