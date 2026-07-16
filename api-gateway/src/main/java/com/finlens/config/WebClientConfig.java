package com.finlens.config;

import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.reactive.function.client.WebClient;

@Configuration
@EnableConfigurationProperties(MlServiceProperties.class)
public class WebClientConfig {
  @Bean
  WebClient mlServiceWebClient(MlServiceProperties properties) {
    return WebClient.builder()
        .baseUrl(properties.getMlService().getBaseUrl())
        .build();
  }
}
