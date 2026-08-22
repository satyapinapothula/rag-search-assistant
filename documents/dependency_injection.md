# Dependency Injection

## Dependency Injection
Dependency injection allows dependencies to be supplied to an object rather than the object creating them itself. Instead of a class instantiating the objects it depends on, those objects are provided ("injected") from the outside, typically by a framework such as Spring.

## The Spring IoC Container
The Spring Inversion of Control (IoC) container is responsible for instantiating, configuring, and managing the lifecycle of application objects, called beans. The container reads configuration metadata, whether from annotations, XML, or Java configuration classes, to know how to create and wire beans together.

## Types of Dependency Injection
Spring supports three main styles of dependency injection: constructor injection, setter injection, and field injection. Constructor injection is generally recommended because it makes dependencies explicit and allows fields to be declared as final, improving immutability and testability.

## The @Autowired Annotation
The `@Autowired` annotation tells Spring to automatically resolve and inject a matching bean into a field, constructor, or setter method. If multiple beans of the same type exist, `@Qualifier` can be used to specify exactly which bean should be injected.

## Benefits of Dependency Injection
Dependency injection reduces coupling between classes, making code easier to test, maintain, and extend. Because dependencies are supplied externally, unit tests can substitute mock or stub implementations without modifying the class under test.

## Bean Scopes
Spring beans can have different scopes, the most common being "singleton" (a single shared instance per Spring container) and "prototype" (a new instance created every time the bean is requested). Choosing the correct scope is important for managing state and resource usage correctly.
