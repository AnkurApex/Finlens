package com.finlens.service;

import com.finlens.model.FilingSummary;
import com.finlens.model.QueryRequest;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Mono;

@Service
public class FinLensMlService {
  private final WebClient webClient;

  public FinLensMlService(WebClient mlServiceWebClient) {
    this.webClient = mlServiceWebClient;
  }

  public Mono<Map> query(QueryRequest request) {
    Map<String, Object> body = new HashMap<>();
    body.put("question", request.question());
    body.put("top_k", request.topK() == null ? 5 : request.topK());
    body.put("min_similarity", request.minSimilarity() == null ? 0.40 : request.minSimilarity());
    if (request.company() != null) {
      body.put("company", request.company());
    }
    if (request.filingId() != null) {
      body.put("filing_id", request.filingId());
    }
    return webClient.post()
        .uri("/query")
        .bodyValue(body)
        .retrieve()
        .bodyToMono(Map.class);
  }

  public List<FilingSummary> filings() {
    return List.of(
        new FilingSummary("AAPL_10K_2025", "Apple Inc.", "SEC EDGAR", "ingested")
    );
  }
}
