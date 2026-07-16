package com.finlens.config;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "finlens")
public class MlServiceProperties {
  private MlService mlService = new MlService();
  private String evalReportPath = "../ml-service/eval/eval_report.md";

  public MlService getMlService() {
    return mlService;
  }

  public void setMlService(MlService mlService) {
    this.mlService = mlService;
  }

  public String getEvalReportPath() {
    return evalReportPath;
  }

  public void setEvalReportPath(String evalReportPath) {
    this.evalReportPath = evalReportPath;
  }

  public static class MlService {
    private String baseUrl = "http://127.0.0.1:8000";

    public String getBaseUrl() {
      return baseUrl;
    }

    public void setBaseUrl(String baseUrl) {
      this.baseUrl = baseUrl;
    }
  }
}
