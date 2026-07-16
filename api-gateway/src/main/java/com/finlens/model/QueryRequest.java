package com.finlens.model;

import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotBlank;

public record QueryRequest(
    @NotBlank String question,
    @Min(1) @Max(20) Integer topK,
    String company,
    String filingId,
    Double minSimilarity
) {}
