# Object-Oriented Programming in Java

## Classes and Objects
A class is a blueprint for creating objects. It defines fields (state) and methods (behavior) that the created objects will have. An object is an instance of a class, created using the `new` keyword in Java.

## Encapsulation
Encapsulation is the practice of keeping fields private within a class and providing access through public getter and setter methods. This protects the internal state of an object from unintended external modification and allows validation logic to be added when values are read or written.

## Inheritance
Inheritance in Java allows a class (subclass) to acquire the fields and methods of another class (superclass) using the `extends` keyword. This promotes code reuse and establishes an "is-a" relationship between classes. Java supports single inheritance for classes, meaning a class can extend only one other class, though it can implement multiple interfaces.

## Polymorphism
Polymorphism allows objects of different classes to be treated as objects of a common superclass. Java supports two kinds of polymorphism: compile-time polymorphism (method overloading) and runtime polymorphism (method overriding), where a subclass provides a specific implementation of a method already defined in its superclass.

## Abstraction
Abstraction focuses on exposing only the essential features of an object while hiding the implementation details. In Java, abstraction is achieved using abstract classes and interfaces. An abstract class can contain both abstract methods (without a body) and concrete methods, while an interface traditionally declares method signatures that implementing classes must define.

## Interfaces
An interface in Java defines a contract of methods that implementing classes must provide. Since Java 8, interfaces can also include default and static methods with implementations, allowing interfaces to evolve without breaking existing implementing classes.
