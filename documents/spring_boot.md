# Spring Boot

## What is Spring Boot
Spring Boot is a framework built on top of the Spring Framework that simplifies the development of stand-alone, production-grade Spring applications. It reduces boilerplate configuration by providing sensible defaults and auto-configuration, allowing developers to get an application running with minimal setup.

## Auto-Configuration
Spring Boot's auto-configuration mechanism automatically configures Spring application beans based on the dependencies present on the classpath. For example, if the Spring Web dependency is on the classpath, Spring Boot automatically configures an embedded web server such as Tomcat.

## Starters
Spring Boot starters are a set of convenient dependency descriptors that bundle commonly used libraries together. For instance, `spring-boot-starter-web` includes everything needed to build a web application, including an embedded servlet container and Spring MVC.

## Embedded Servers
Unlike traditional Spring applications that require deployment to an external application server, Spring Boot applications include an embedded server (Tomcat, Jetty, or Undertow) inside the packaged JAR file. This means a Spring Boot application can be run directly using `java -jar` without any separate server installation.

## Spring Boot Actuator
Spring Boot Actuator provides production-ready features such as health checks, metrics, and application monitoring endpoints out of the box. These endpoints can be exposed over HTTP or JMX and are commonly used in DevOps and observability pipelines.

## Application Properties
Spring Boot applications are typically configured using an `application.properties` or `application.yml` file. These files allow developers to externalize configuration such as database URLs, server ports, and logging levels without changing the source code.
