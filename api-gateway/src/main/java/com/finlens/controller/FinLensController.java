package com.finlens.controller;

import com.finlens.model.FilingSummary;
import com.finlens.model.QueryRequest;
import com.finlens.service.EvalReportService;
import com.finlens.service.FinLensMlService;
import jakarta.validation.Valid;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import reactor.core.publisher.Mono;

@RestController
@RequestMapping("/api")
public class FinLensController {
  private final FinLensMlService mlService;
  private final EvalReportService evalReportService;

  public FinLensController(FinLensMlService mlService, EvalReportService evalReportService) {
    this.mlService = mlService;
    this.evalReportService = evalReportService;
  }

  @PostMapping("/query")
  public Mono<Map> query(@Valid @RequestBody QueryRequest request) {
    return mlService.query(request);
  }

  @GetMapping("/filings")
  public List<FilingSummary> filings() {
    return mlService.filings();
  }

  @GetMapping(value = "/eval-report", produces = "text/markdown")
  public String evalReport() throws IOException {
    return evalReportService.readReport();
  }
}
