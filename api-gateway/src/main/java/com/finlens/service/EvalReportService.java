package com.finlens.service;

import com.finlens.config.MlServiceProperties;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.springframework.stereotype.Service;

@Service
public class EvalReportService {
  private final MlServiceProperties properties;

  public EvalReportService(MlServiceProperties properties) {
    this.properties = properties;
  }

  public String readReport() throws IOException {
    Path path = Path.of(properties.getEvalReportPath()).normalize();
    if (!Files.exists(path)) {
      return "# FinLens Eval Report\n\nNo eval report has been generated yet.";
    }
    return Files.readString(path);
  }
}
