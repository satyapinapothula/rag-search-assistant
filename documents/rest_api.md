# REST APIs with Spring Boot

## What is a REST API
A REST API (Representational State Transfer) is an architectural style for designing networked applications. It uses standard HTTP methods such as GET, POST, PUT, DELETE, and PATCH to perform operations on resources, which are typically represented as URLs (endpoints).

## Building REST Controllers
In Spring Boot, REST endpoints are typically created using the `@RestController` annotation, which combines `@Controller` and `@ResponseBody`. Methods within a REST controller are mapped to specific HTTP routes using annotations like `@GetMapping`, `@PostMapping`, `@PutMapping`, and `@DeleteMapping`.

## Request and Response Bodies
Spring Boot automatically converts Java objects to JSON (and vice versa) using the Jackson library, provided it is on the classpath. This allows developers to accept JSON request bodies as method parameters annotated with `@RequestBody` and return Java objects that are automatically serialized into JSON responses.

## Status Codes
REST APIs communicate the outcome of a request using HTTP status codes. Common examples include 200 OK for successful requests, 201 Created for successful resource creation, 400 Bad Request for invalid client input, 404 Not Found when a resource does not exist, and 500 Internal Server Error for unexpected server failures.

## Path Variables and Query Parameters
Spring Boot allows extracting values from the URL path using `@PathVariable` and from query strings using `@RequestParam`. These annotations make it straightforward to build flexible endpoints that accept dynamic input.

## Exception Handling in REST APIs
Spring Boot provides `@ExceptionHandler` and `@ControllerAdvice` to centralize error handling across REST controllers, allowing developers to return consistent, well-structured error responses instead of letting raw exceptions propagate to the client.
